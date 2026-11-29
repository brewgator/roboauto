#!/usr/bin/env python3

"""Tests for NIP-17 Nostr chat message sending.

All keys are throwaway-generated; no live relay connections are made.
Tests cover:
  - Round-trip: build gift wrap → unwrap → verify kind-14 content and tags
  - Key consistency check: mismatch returns False before attempting network
  - Missing nostr pubkeys (pre-v0.8.8 coordinator): returns None
  - Tor not configured: returns False before attempting network
  - Relay URL format: matches the ws://<host>/relay pattern used by coordinator_relays_get
"""

import unittest
from unittest.mock import patch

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
            "testcoord": {"url": "http://testcoord.i2p", "nostr_pubkey": "aa" * 32}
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


if __name__ == "__main__":
    unittest.main()
