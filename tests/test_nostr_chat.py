#!/usr/bin/env python3

"""Tests for NIP-17 Nostr chat message sending.

All keys are throwaway-generated; no live relay connections are made.
Tests cover:
  - Round-trip: build gift wrap → unwrap → verify kind-14 content and tags
  - Key consistency check: mismatch returns False before attempting network
  - Missing nostr pubkeys (pre-v0.8.8 coordinator): returns None
  - Tor not configured: returns False before attempting network
  - Relay URL format: matches the ws://<host>/relay pattern used by coordinator_relays_get
  - Stale order data: saved order missing taker pubkey → refetch → Nostr send proceeds
"""

import json
import unittest
from unittest.mock import patch, MagicMock, AsyncMock

from nostr_sdk import Keys, PublicKey, SecretKey, Tag, nip17_make_private_msg, UnwrappedGift

from roboauto.global_state import roboauto_options
from roboauto.nostr import nostr_send_chat_message, nostr_pubkey_from_token, coordinator_relays_get
from roboauto.utils import sha512_sha256


def _make_token_and_order(is_maker=True):
    """Return (token, order_response_json) using throwaway generated keys.

    The token is the hex of a generated secret key.  nostr_pubkey_from_token
    derives sha512_sha256(token) → SecretKey → pubkey, so we pre-derive the
    expected pubkey and place it in the order dict.
    """
    token = Keys.generate().secret_key().to_hex()
    derived_pubkey = Keys(SecretKey.parse(sha512_sha256(token))).public_key().to_hex()
    peer_pubkey = Keys.generate().public_key().to_hex()

    order = {
        "is_maker": is_maker,
        "maker_nostr_pubkey": derived_pubkey if is_maker else peer_pubkey,
        "taker_nostr_pubkey": peer_pubkey if is_maker else derived_pubkey,
    }
    return token, order


class TestNip17RoundTrip(unittest.TestCase):
    """Pure crypto round-trip: build gift wrap, unwrap, verify inner rumor."""

    def test_content_and_tags_survive_unwrap(self):
        """Kind-14 content, order_id tag, and both p-tags survive gift-wrap round-trip."""
        sender_keys = Keys.generate()
        receiver_keys = Keys.generate()

        relay_url = "ws://testcoord.i2p/relay"
        coordinator = "testcoord"
        order_id = "99"
        message = "please send payment details"

        own_pubkey = sender_keys.public_key().to_hex()
        peer_pubkey = receiver_keys.public_key().to_hex()

        # Peer copy: extra tags mirror EncryptedNostrChat sendToNostr() index.tsx:220-228
        peer_extra_tags = [
            Tag.parse(["order_id", f"{coordinator}/{order_id}"]),
            Tag.parse(["p", own_pubkey, relay_url]),
        ]
        event = nip17_make_private_msg(
            sender_keys,
            PublicKey.parse(peer_pubkey),
            message,
            rumor_extra_tags=peer_extra_tags,
        )

        self.assertEqual(event.kind().as_u16(), 1059)  # outer gift wrap (NIP-59)

        gift = UnwrappedGift.from_gift_wrap(receiver_keys, event)
        rumor = gift.rumor()

        self.assertEqual(rumor.kind().as_u16(), 14)  # inner DM rumor (NIP-17)
        self.assertEqual(rumor.content(), message)
        self.assertEqual(rumor.author().to_hex(), own_pubkey)

        tags = [tag.to_vec() for tag in rumor.tags()]

        order_id_tags = [t for t in tags if t[0] == "order_id"]
        self.assertEqual(len(order_id_tags), 1)
        self.assertEqual(order_id_tags[0][1], f"{coordinator}/{order_id}")

        p_pubkeys = {t[1] for t in tags if t[0] == "p"}
        self.assertIn(own_pubkey, p_pubkeys)
        self.assertIn(peer_pubkey, p_pubkeys)

    def test_self_copy_unwrappable_by_sender(self):
        """Self copy (gift-wrapped for own key) is unwrappable and contains both p-tags."""
        sender_keys = Keys.generate()
        receiver_keys = Keys.generate()

        relay_url = "ws://testcoord.i2p/relay"
        coordinator = "testcoord"
        order_id = "7"
        message = "invoice incoming"

        own_pubkey = sender_keys.public_key().to_hex()
        peer_pubkey = receiver_keys.public_key().to_hex()

        # Self copy: extra tags include peer's p-tag with relay hint
        own_extra_tags = [
            Tag.parse(["order_id", f"{coordinator}/{order_id}"]),
            Tag.parse(["p", peer_pubkey, relay_url]),
        ]
        event = nip17_make_private_msg(
            sender_keys,
            PublicKey.parse(own_pubkey),  # addressed to self
            message,
            rumor_extra_tags=own_extra_tags,
        )

        gift = UnwrappedGift.from_gift_wrap(sender_keys, event)
        rumor = gift.rumor()
        self.assertEqual(rumor.content(), message)

        p_pubkeys = {t[1] for t in [tag.to_vec() for tag in rumor.tags()] if t[0] == "p"}
        self.assertIn(own_pubkey, p_pubkeys)
        self.assertIn(peer_pubkey, p_pubkeys)


class TestNostrSendChatMessageLogic(unittest.TestCase):
    """Unit tests for nostr_send_chat_message pre-network logic (no live relay)."""

    def setUp(self):
        self._orig_tor_host = roboauto_options.get("tor_host")
        self._orig_tor_port = roboauto_options.get("tor_port")
        self._orig_timeout = roboauto_options.get("requests_timeout")
        self._orig_fed = roboauto_options.get("federation")

        roboauto_options["tor_host"] = "127.0.0.1"
        roboauto_options["tor_port"] = 9050
        roboauto_options["requests_timeout"] = 10
        roboauto_options["federation"] = {
            "testcoord": {
                "url": "http://testcoord.i2p",
                "nostr_pubkey": "aa" * 32,
                "short_alias": "testcoordination",
            }
        }

    def tearDown(self):
        roboauto_options["tor_host"] = self._orig_tor_host
        roboauto_options["tor_port"] = self._orig_tor_port
        roboauto_options["requests_timeout"] = self._orig_timeout
        roboauto_options["federation"] = self._orig_fed

    def test_missing_nostr_pubkeys_returns_none(self):
        """Returns None when order has no nostr pubkeys (pre-v0.8.8 coordinator)."""
        result = nostr_send_chat_message("anytoken", {}, "testcoord", "1", "hi")
        self.assertIsNone(result)

    def test_missing_taker_pubkey_returns_none(self):
        """Returns None when only maker pubkey is present."""
        order = {"is_maker": True, "maker_nostr_pubkey": "ab" * 32, "taker_nostr_pubkey": ""}
        result = nostr_send_chat_message("anytoken", order, "testcoord", "1", "hi")
        self.assertIsNone(result)

    def test_key_mismatch_returns_false(self):
        """Returns False when derived pubkey doesn't match coordinator's registered pubkey."""
        token, order = _make_token_and_order(is_maker=True)
        # Corrupt maker_nostr_pubkey so it doesn't match our derived key.
        order["maker_nostr_pubkey"] = Keys.generate().public_key().to_hex()

        result = nostr_send_chat_message(token, order, "testcoord", "1", "hi")
        self.assertIs(result, False)

    def test_key_mismatch_as_taker_returns_false(self):
        """Key mismatch is detected correctly when is_maker is False."""
        token, order = _make_token_and_order(is_maker=False)
        order["taker_nostr_pubkey"] = Keys.generate().public_key().to_hex()

        result = nostr_send_chat_message(token, order, "testcoord", "1", "hi")
        self.assertIs(result, False)

    def test_tor_host_not_configured_returns_false(self):
        """Returns False when tor_host is empty string (fail closed)."""
        roboauto_options["tor_host"] = ""
        token, order = _make_token_and_order()

        result = nostr_send_chat_message(token, order, "testcoord", "1", "hi")
        self.assertIs(result, False)

    def test_tor_port_not_configured_returns_false(self):
        """Returns False when tor_port is falsy (fail closed)."""
        roboauto_options["tor_port"] = 0
        token, order = _make_token_and_order()

        result = nostr_send_chat_message(token, order, "testcoord", "1", "hi")
        self.assertIs(result, False)

    def test_relay_url_format(self):
        """coordinator_relays_get() returns ws://<host>/relay (no trailing slash).

        The v0.8.8 client builds the same path with a trailing slash via
        Coordinator.model.ts getRelayUrl() → url + '/relay/'; functionally equivalent.
        """
        relays = coordinator_relays_get()
        self.assertEqual(len(relays), 1)
        self.assertEqual(relays[0], "ws://testcoord.i2p/relay")

    def test_asyncio_run_called_when_config_valid(self):
        """asyncio.run is invoked (Tor + keys are valid), no actual network connection."""
        token, order = _make_token_and_order(is_maker=True)

        with patch("roboauto.nostr.asyncio.run") as mock_run:
            mock_run.return_value = True
            result = nostr_send_chat_message(token, order, "testcoord", "1", "hello")

        self.assertTrue(mock_run.called)
        self.assertTrue(result)


class TestRefetchStaleOrder(unittest.TestCase):
    """Saved order missing taker_nostr_pubkey → refetch from API → Nostr send proceeds."""

    def setUp(self):
        self._saved = {k: roboauto_options.get(k) for k in
                       ("tor_host", "tor_port", "requests_timeout", "federation")}
        roboauto_options["tor_host"] = "127.0.0.1"
        roboauto_options["tor_port"] = 9050
        roboauto_options["requests_timeout"] = 10
        roboauto_options["federation"] = {
            "testcoord": {
                "url": "http://testcoord.i2p",
                "nostr_pubkey": "aa" * 32,
                "short_alias": "testcoordination",
            }
        }

    def tearDown(self):
        roboauto_options.update(self._saved)

    def _make_full_order(self, is_maker=True):
        """Return (token, complete order_response_json) with both nostr pubkeys present."""
        token = Keys.generate().secret_key().to_hex()
        derived = Keys(SecretKey.parse(sha512_sha256(token))).public_key().to_hex()
        peer = Keys.generate().public_key().to_hex()
        order = {
            "is_maker": is_maker,
            "maker_nostr_pubkey": derived if is_maker else peer,
            "taker_nostr_pubkey": peer if is_maker else derived,
        }
        return token, order

    def test_refetch_supplies_missing_taker_pubkey(self):
        """When saved order has no taker_nostr_pubkey, a fresh API fetch fills it in
        and nostr_send_chat_message proceeds (asyncio.run is mocked to avoid a live relay)."""
        from roboauto.chat import robot_send_chat_message
        from roboauto.utils import json_loads as real_json_loads

        token, full_order = self._make_full_order(is_maker=True)

        stale_order_dic = {
            "order_response_json": {
                "is_maker": True,
                "maker_nostr_pubkey": full_order["maker_nostr_pubkey"],
                "taker_nostr_pubkey": "",  # ← taker hasn't bonded in saved snapshot
            }
        }

        fresh_resp = MagicMock()
        fresh_resp.text = json.dumps(full_order)

        robot_dic = {
            "name": "testrobot",
            "state": "active",
            "dir": "/fake/dir",
            "token": token,
            "coordinator": "testcoord",
        }

        # json_loads is called twice in the happy path:
        #   call 1: parse chat-post API response  → return {}
        #   call 2: parse fresh order API response → return full_order via real parser
        call_n = [0]
        def selective_json_loads(s):
            call_n[0] += 1
            return {} if call_n[0] == 1 else real_json_loads(s)

        with patch("roboauto.chat.order_dic_from_robot_dir", return_value=stale_order_dic), \
             patch("roboauto.chat.order_robot_get_last_order_id", return_value="42"), \
             patch("roboauto.chat.robot_get_current_fingerprint", return_value="FAKEPRINT"), \
             patch("roboauto.chat.robot_get_peer_fingerprint", return_value="PEERPRINT"), \
             patch("roboauto.chat.gpg_encrypt_sign_message",
                   return_value="-----BEGIN PGP MESSAGE-----\nfake\n-----END PGP MESSAGE-----"), \
             patch("roboauto.chat.string_to_multiline_format", side_effect=lambda x: x), \
             patch("roboauto.chat.requests_api_chat_post", return_value=MagicMock()), \
             patch("roboauto.chat.response_is_error", return_value=False), \
             patch("roboauto.chat.json_loads", side_effect=selective_json_loads), \
             patch("roboauto.chat.requests_api_order", return_value=fresh_resp) as mock_refetch, \
             patch("roboauto.nostr.asyncio.run", return_value=True) as mock_nostr_run:

            result = robot_send_chat_message(robot_dic, "send payment details")

        # Verify the refetch was triggered by the missing taker pubkey.
        mock_refetch.assert_called_once()
        # Verify nostr_send_chat_message got past all guards and attempted to publish.
        self.assertTrue(mock_nostr_run.called)
        # Result is status_char ("E" for an encrypted message), not "W" or False.
        self.assertIn(result, ("E", "N"))


class TestOrderIdTagUsesShortAlias(unittest.TestCase):
    """Regression: order_id tag must use short_alias, not the config key."""

    def setUp(self):
        self._saved = {k: roboauto_options.get(k) for k in
                       ("tor_host", "tor_port", "requests_timeout", "federation")}
        roboauto_options["tor_host"] = "127.0.0.1"
        roboauto_options["tor_port"] = 9050
        roboauto_options["requests_timeout"] = 10
        # config key "frp" differs from short_alias "freeport" — mirrors the real
        # FreePort coordinator setup that exposed the bug.
        roboauto_options["federation"] = {
            "frp": {
                "url": "http://freeport.i2p",
                "nostr_pubkey": "bb" * 32,
                "short_alias": "freeport",
            }
        }

    def tearDown(self):
        roboauto_options.update(self._saved)

    def test_both_events_carry_short_alias_order_id(self):
        """Both peer copy and self copy must have order_id == 'freeport/123', not 'frp/123'."""
        token, order = _make_token_and_order(is_maker=True)
        # Rekey the order pubkeys under the "frp" coordinator's nostr_pubkey slot —
        # the order dict is coordinator-agnostic, so this just works.

        captured_calls = []

        def fake_nip17(keys, receiver, content, rumor_extra_tags=None):
            captured_calls.append(list(rumor_extra_tags) if rumor_extra_tags else [])
            return MagicMock()

        mock_client = AsyncMock()
        mock_client.try_connect.return_value = MagicMock(failed={})
        mock_client.send_event.return_value = MagicMock(failed={})

        with patch("roboauto.nostr.nip17_make_private_msg", side_effect=fake_nip17), \
             patch("roboauto.nostr.ClientBuilder") as mock_builder:
            mock_builder.return_value.proxy.return_value.build.return_value = mock_client

            result = nostr_send_chat_message(token, order, "frp", "123", "pay me")

        self.assertTrue(result)
        # nip17_make_private_msg must have been called twice (peer + self copy).
        self.assertEqual(len(captured_calls), 2, "expected two nip17 calls (peer + self)")

        for i, call_tags in enumerate(captured_calls):
            order_id_values = [
                tag.to_vec()[1] for tag in call_tags
                if tag.to_vec()[0] == "order_id"
            ]
            self.assertEqual(len(order_id_values), 1,
                             f"call {i}: expected exactly one order_id tag")
            self.assertEqual(
                order_id_values[0], "freeport/123",
                f"call {i}: got {order_id_values[0]!r}, want 'freeport/123' — "
                "config key 'frp' must NOT appear in the order_id tag"
            )


if __name__ == "__main__":
    unittest.main()
