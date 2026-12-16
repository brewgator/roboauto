#!/usr/bin/env python3

"""nostr.py"""

# pylint: disable=C0116 missing-function-docstring

import datetime
import asyncio
import re
from nostr_sdk import \
    PublicKey, SecretKey, Keys, ClientBuilder, Proxy, RelayUrl, \
    EventBuilder, Kind, Tag, Timestamp, nip17_make_private_msg

from roboauto.logger import print_out, print_err
from roboauto.utils import \
    roboauto_options, sha512_sha256, \
    roboauto_get_coordinator_url, roboauto_get_coordinator_nostr_pubkey, \
    roboauto_get_short_alias
from roboauto.date_utils import get_current_timestamp


def nostr_pubkey_from_token(token):
    # https://github.com/RoboSats/robosats/pull/2055/files
    nostr_seckey = SecretKey.parse(sha512_sha256(token))
    nostr_pubkey = Keys(nostr_seckey).public_key().to_hex()

    return nostr_pubkey


def coordinator_relays_get():
    relays_list = []

    for coord_name in list(roboauto_options["federation"]):
        coord_url = roboauto_get_coordinator_url(coord_name)
        nostr_pubkey = roboauto_get_coordinator_nostr_pubkey(coord_name)
        if not coord_url or not nostr_pubkey:
            continue
        relays_list.append("ws://" + coord_url.split("/", 2)[2] + "/relay")

    return relays_list


def nostr_send_chat_message(token, order_response_json, coordinator, order_id, message):
    """Send a NIP-17 direct message to both trade peers over the coordinator relay.

    Returns True on success, None if Nostr is not applicable for this order
    (nostr pubkeys absent → pre-v0.8.8 coordinator), False on any error.

    The inner rumor (kind 14) tag structure mirrors EncryptedNostrChat sendToNostr():
      frontend/src/components/TradeBox/EncryptedChat/index.tsx lines 220-228
    nip17_make_private_msg auto-inserts ['p', receiver] without relay hint;
    extra_tags append ['order_id', ...] and the sender's ['p', own_pubkey, relay_url].
    Relay URL is built the same way as coordinator_relays_get() line 36 here:
      "ws://" + coord_url.split("/", 2)[2] + "/relay"
    The v0.8.8 client derives the same path with a trailing slash (Coordinator.model.ts
    getRelayUrl() → url + '/relay/'); functionally equivalent for relay subscriptions.
    """
    coord_nostr_pubkey = roboauto_get_coordinator_nostr_pubkey(coordinator)
    if coord_nostr_pubkey is False:
        # roboauto_get_coordinator_nostr_pubkey already printed an error.
        return False
    if not coord_nostr_pubkey:
        print_err(
            f"federation.{coordinator}.nostr_pubkey is empty; "
            "set it to the coordinator's 64-char hex Nostr pubkey"
        )
        return False
    if not re.fullmatch(r"[0-9a-f]{64}", coord_nostr_pubkey):
        print_err(
            f"federation.{coordinator}.nostr_pubkey is malformed "
            f"({coord_nostr_pubkey!r}); expected 64 lowercase hex chars"
        )
        return False

    is_maker = order_response_json.get("is_maker", None)
    maker_nostr_pubkey = order_response_json.get("maker_nostr_pubkey") or ""
    taker_nostr_pubkey = order_response_json.get("taker_nostr_pubkey") or ""

    if not maker_nostr_pubkey or not taker_nostr_pubkey:
        return None  # Pre-v0.8.8 coordinator; Nostr not in use. Skip silently.

    short_alias = roboauto_get_short_alias(coordinator)
    if short_alias is False:
        return False

    own_nostr_pubkey = nostr_pubkey_from_token(token)
    expected_own_pubkey = maker_nostr_pubkey if is_maker else taker_nostr_pubkey
    peer_nostr_pubkey = taker_nostr_pubkey if is_maker else maker_nostr_pubkey

    if own_nostr_pubkey != expected_own_pubkey:
        print_err(
            f"nostr pubkey mismatch: derived {own_nostr_pubkey[:16]}... "
            f"but coordinator has {expected_own_pubkey[:16]}..."
        )
        return False

    coord_url = roboauto_get_coordinator_url(coordinator)
    if not coord_url:
        print_err(f"cannot get coordinator URL for {coordinator}")
        return False
    relay_url = "ws://" + coord_url.split("/", 2)[2] + "/relay"

    tor_host = roboauto_options["tor_host"]
    tor_port = roboauto_options["tor_port"]
    if not tor_host or not tor_port:
        print_err("Tor proxy not configured; refusing Nostr relay connection without it")
        return False

    async def _send():
        client = ClientBuilder().proxy(Proxy.all(f"{tor_host}:{tor_port}")).build()
        await client.add_relay(RelayUrl.parse(relay_url))
        connection_output = await client.try_connect(
            datetime.timedelta(seconds=roboauto_options["requests_timeout"])
        )
        for key, value in connection_output.failed.items():
            print_err(f"{key} connecting {value}", error=False)

        own_keys = Keys(SecretKey.parse(sha512_sha256(token)))

        # Peer copy: gift-wrapped for peer; inner rumor carries own p-tag so the
        # peer's client can verify both parties' pubkeys are in the order's set.
        peer_extra_tags = [
            Tag.parse(["order_id", f"{short_alias}/{order_id}"]),
            Tag.parse(["p", own_nostr_pubkey, relay_url]),
        ]
        peer_event = nip17_make_private_msg(
            own_keys,
            PublicKey.parse(peer_nostr_pubkey),
            message,
            rumor_extra_tags=peer_extra_tags,
        )
        peer_output = await client.send_event(peer_event)

        # Self copy: gift-wrapped for ourselves so our own client sees the sent message.
        own_extra_tags = [
            Tag.parse(["order_id", f"{short_alias}/{order_id}"]),
            Tag.parse(["p", peer_nostr_pubkey, relay_url]),
        ]
        own_event = nip17_make_private_msg(
            own_keys,
            PublicKey.parse(own_nostr_pubkey),
            message,
            rumor_extra_tags=own_extra_tags,
        )
        own_output = await client.send_event(own_event)

        await client.disconnect()

        failed_msgs = []
        for key, value in peer_output.failed.items():
            failed_msgs.append(f"peer: {key} {value}")
        for key, value in own_output.failed.items():
            failed_msgs.append(f"self: {key} {value}")
        if failed_msgs:
            print_err("nostr send failed: " + "; ".join(failed_msgs))
            return False

        return True

    return asyncio.run(_send())


def nostr_create_publish_event(
    token, coord_pubkey, coord_token, coord_short_alias, order_id, rating
):
    async def _nostr_create_publish_event():
        review_id = 31986

        tor_host = roboauto_options["tor_host"]
        tor_port = roboauto_options["tor_port"]
        client = ClientBuilder().proxy(Proxy.all(
            f"{tor_host}:{tor_port}"
        )).build()

        for relay in coordinator_relays_get():
            await client.add_relay(RelayUrl.parse(relay))

        connection_output = await client.try_connect(
            datetime.timedelta(seconds=roboauto_options["requests_timeout"])
        )
        for key, value in connection_output.failed.items():
            print_err(f"{key} connecting {value}", error=False)

        nostr_keys = Keys(SecretKey.parse(sha512_sha256(token)))

        event_builder = EventBuilder(Kind(review_id), "")\
            .custom_created_at(Timestamp.from_secs(get_current_timestamp()))\
            .tags([
                Tag.custom("sig", [coord_token]),
                Tag.identifier(f"{coord_short_alias}:{order_id}"),
                Tag.public_key(PublicKey.parse(coord_pubkey)),
                Tag.custom("rating", [str(rating)]),
            ])

        event = event_builder.finalize(nostr_keys)

        event_output = await client.send_event(event)
        for key, value in event_output.failed.items():
            print_err(f"{key} sending event {value}", error=False)

        await client.disconnect()

        print_out(event.as_pretty_json())

        return True

    return asyncio.run(_nostr_create_publish_event())
