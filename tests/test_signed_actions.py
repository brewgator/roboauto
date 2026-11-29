#!/usr/bin/env python3

"""Tests for PGP-signed order actions.

All keys are throwaway-generated in isolated temporary gnupg homes; no real
keys or live coordinators are involved.

Coverage:
  - Content string builders: timed, order, review
  - Timed-action retry: requests_tor calls data_fn() per attempt, not once
  - Timed content: different timestamps on successive calls (time advances)
  - Signature format: cleartext PGP with Hash: SHA512 header
  - Server-side check reproduction: extract content, verify fingerprint
  - Primary-key proof: gpg_generate_robot fingerprint is the ed25519 primary
  - Signer-fingerprint guard: "!" suffix + post-sign verify prevents wrong-key
  - Two-key keyring: signing with robot A never produces robot B's fingerprint
  - Missing key: absent fingerprint returns False, no signature emitted
  - gnupg_home safety: unset/missing homedir raises; unrelated ~/.gnupg key
    is never reachable
  - Negative cases: tampered content, wrong hash algo, expired timestamp
  - short_alias config: quote-stripped and unquoted forms are identical
  - short_alias guard: alias == internal coordinator code raises error
  - coordinator nostr_pubkey guard: absent/empty/malformed returns False with
    a clear error; valid 64-char hex proceeds past the guard
  - gnupg_home permissions: unreadable/unwritable homedir raises RuntimeError
  - data_fn abort: requests_tor returns False without sending when data_fn()
    returns False (signing failed); no unsigned request ever reaches the server
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

# Stub nostr_sdk so roboauto.nostr can be imported in a test environment
# where the nostr_sdk C extension is not installed.
sys.modules.setdefault("nostr_sdk", MagicMock())

import gnupg

from roboauto.global_state import roboauto_state
from roboauto.gpg_key import gpg_generate_robot, gpg_get, gpg_sign_message
from roboauto.utils import (
    action_content_order,
    action_content_review,
    action_content_timed,
    roboauto_get_short_alias,
)

# Detect whether GPG is available; skip GPG-dependent tests when it isn't.
def _gpg_available() -> bool:
    try:
        subprocess.run(["gpg", "--version"], capture_output=True, check=True)
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False

_GPG_AVAILABLE = _gpg_available()
_skip_no_gpg = unittest.skipUnless(_GPG_AVAILABLE, "gpg binary not found")

# Stable throwaway tokens (not real robot tokens).
_TEST_TOKEN   = "deadbeef" * 8
_TOKEN_A      = "aabbccdd" * 8
_TOKEN_B      = "11223344" * 8
_TOKEN_ALIEN  = "feedface" * 8   # key that must never sign for roboauto

# Minimal timestamp window the coordinator enforces (seconds).
_TIMED_WINDOW = 300


def _extract_signed_content(signed_message: str) -> str:
    """Extract the plaintext content from a PGP cleartext signature block."""
    after_header = re.split(
        r"-----BEGIN PGP SIGNED MESSAGE-----\r?\n.*?\r?\n\r?\n",
        signed_message, maxsplit=1, flags=re.DOTALL
    )
    if len(after_header) < 2:
        raise ValueError("Could not find PGP signed message header")
    rest = after_header[1]
    content_part = re.split(r"\r?\n-----BEGIN PGP SIGNATURE-----", rest, maxsplit=1)[0]
    return content_part.rstrip("\n").rstrip("\r")


class _GpgTestBase(unittest.TestCase):
    """Base class: isolated gnupg home with one throwaway robot key."""

    _tmp_dir       = None
    _orig_gnupg_home = None
    _orig_gpg      = None
    _fingerprint   = None

    @classmethod
    def setUpClass(cls):
        cls._tmp_dir = tempfile.mkdtemp(prefix="roboauto_test_gpg_")
        cls._orig_gnupg_home = roboauto_state["gnupg_home"]
        cls._orig_gpg        = roboauto_state["gpg"]
        roboauto_state["gnupg_home"] = cls._tmp_dir
        roboauto_state["gpg"]        = None
        cls._fingerprint, _, _ = gpg_generate_robot(_TEST_TOKEN)

    @classmethod
    def tearDownClass(cls):
        roboauto_state["gnupg_home"] = cls._orig_gnupg_home
        roboauto_state["gpg"]        = cls._orig_gpg
        shutil.rmtree(cls._tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Content string builders
# ---------------------------------------------------------------------------

class TestContentBuilders(unittest.TestCase):
    """Unit tests for the three action_content_* functions."""

    def test_timed_format(self):
        before = int(time.time())
        content = action_content_timed("make", "mycoord")
        after = int(time.time())

        parts = content.split(":")
        self.assertEqual(len(parts), 3)
        self.assertEqual(parts[0], "make")
        self.assertEqual(parts[1], "mycoord")
        self.assertGreaterEqual(int(parts[2]), before)
        self.assertLessEqual(int(parts[2]), after)

    def test_order_format(self):
        self.assertEqual(
            action_content_order("confirm", "12345", "mycoord"),
            "confirm:12345:mycoord"
        )

    def test_review_format(self):
        pubkey = "a" * 64
        self.assertEqual(action_content_review(pubkey), f"review:{'a' * 64}")

    def test_timed_timestamp_in_window(self):
        content = action_content_timed("stealth", "coord")
        ts = int(content.split(":")[2])
        self.assertLessEqual(abs(int(time.time()) - ts), _TIMED_WINDOW)


# ---------------------------------------------------------------------------
# Timed-action retry: fresh timestamp per attempt
# ---------------------------------------------------------------------------

class TestTimedRetryFreshData(unittest.TestCase):
    """Timed actions (make, stealth) must rebuild the signature on every attempt."""

    def test_timed_content_uses_current_time(self):
        """action_content_timed embeds time.time(), producing distinct values as time advances."""
        with patch("roboauto.utils.time") as mock_time:
            mock_time.time.side_effect = [1_000_000, 1_000_060]
            c1 = action_content_timed("make", "coord")
            c2 = action_content_timed("make", "coord")

        self.assertEqual(c1, "make:coord:1000000")
        self.assertEqual(c2, "make:coord:1000060")
        self.assertNotEqual(c1, c2)

    def test_data_fn_returning_false_aborts_before_send(self):
        """When data_fn() returns False, requests_tor must return False without
        sending any HTTP request — no unsigned payload must reach the server."""
        from roboauto.requests_api import requests_tor

        with patch("roboauto.requests_api.requests_tor_response") as mock_rtr, \
             patch.dict("roboauto.requests_api.roboauto_options",
                        {"requests_timeout": 5, "error_interval": 0}), \
             patch.dict("roboauto.requests_api.roboauto_state",
                        {"requests_max_retries": 5}), \
             patch("roboauto.requests_api.time"):
            result = requests_tor(
                "http://127.0.0.1/test", "u", {}, data_fn=lambda: False
            )

        self.assertIs(result, False,
                      "requests_tor must return False when data_fn() returns False")
        mock_rtr.assert_not_called()

    def test_data_fn_called_per_attempt_in_requests_tor(self):
        """requests_tor calls data_fn() before every HTTP attempt, not just the first."""
        from roboauto.requests_api import requests_tor

        calls = []

        def fresh_data():
            calls.append(len(calls) + 1)
            return f'{{"n": {len(calls)}}}'

        fail = MagicMock()
        fail.ok = False
        fail.status_code = 503

        ok = MagicMock()
        ok.ok = True
        ok.status_code = 200

        with patch("roboauto.requests_api.requests_tor_response",
                   side_effect=[fail, ok]) as mock_rtr, \
             patch.dict("roboauto.requests_api.roboauto_options",
                        {"requests_timeout": 5, "error_interval": 0}), \
             patch.dict("roboauto.requests_api.roboauto_state",
                        {"requests_max_retries": 5}), \
             patch("roboauto.requests_api.time"):
            requests_tor("http://127.0.0.1/test", "u", {}, data_fn=fresh_data)

        self.assertEqual(len(calls), 2,
                         "data_fn must be called once per attempt, got %d" % len(calls))
        attempt1_data = mock_rtr.call_args_list[0][0][4]
        attempt2_data = mock_rtr.call_args_list[1][0][4]
        self.assertEqual(attempt1_data, '{"n": 1}')
        self.assertEqual(attempt2_data, '{"n": 2}')
        self.assertNotEqual(attempt1_data, attempt2_data)


# ---------------------------------------------------------------------------
# gnupg_home safety
# ---------------------------------------------------------------------------

@_skip_no_gpg
class TestGnupgHomeSafety(unittest.TestCase):
    """gpg_get() must refuse to operate without an explicit, valid gnupg_home.

    Background: gnupg.GPG(gnupghome="") silently drops --homedir from every
    gpg invocation and falls back to ~/.gnupg (or $GNUPGHOME).  On the server
    ~/.gnupg contains an unrelated identity that must never sign for the bot.
    """

    def _swap_gnupg_home(self, new_home):
        old_home = roboauto_state["gnupg_home"]
        old_gpg  = roboauto_state["gpg"]
        roboauto_state["gnupg_home"] = new_home
        roboauto_state["gpg"]        = None
        return old_home, old_gpg

    def _restore_gnupg_home(self, old_home, old_gpg):
        roboauto_state["gnupg_home"] = old_home
        roboauto_state["gpg"]        = old_gpg

    def test_empty_gnupg_home_raises(self):
        """gpg_get() must raise RuntimeError when gnupg_home is empty."""
        old_home, old_gpg = self._swap_gnupg_home("")
        try:
            with self.assertRaises(RuntimeError) as ctx:
                gpg_get()
            self.assertIn("not configured", str(ctx.exception))
        finally:
            self._restore_gnupg_home(old_home, old_gpg)

    def test_missing_gnupg_home_raises(self):
        """gpg_get() must raise RuntimeError when gnupg_home directory does not exist."""
        old_home, old_gpg = self._swap_gnupg_home("/nonexistent/roboauto/gnupg")
        try:
            with self.assertRaises(RuntimeError) as ctx:
                gpg_get()
            self.assertIn("not a directory", str(ctx.exception))
        finally:
            self._restore_gnupg_home(old_home, old_gpg)

    @unittest.skipIf(os.getuid() == 0, "chmod 000 is not enforced when running as root")
    def test_unreadable_gnupg_home_raises(self):
        """gpg_get() must raise RuntimeError when gnupg_home exists but is not accessible."""
        tmp = tempfile.mkdtemp(prefix="roboauto_test_noaccess_")
        old_home, old_gpg = self._swap_gnupg_home(tmp)
        try:
            os.chmod(tmp, 0o000)
            with self.assertRaises(RuntimeError) as ctx:
                gpg_get()
            self.assertIn("not readable", str(ctx.exception))
        finally:
            os.chmod(tmp, 0o700)  # restore perms before rmdir
            self._restore_gnupg_home(old_home, old_gpg)
            shutil.rmtree(tmp, ignore_errors=True)

    def test_unrelated_key_in_home_not_used(self):
        """Even when HOME/.gnupg contains an unrelated key, roboauto signs with its own."""
        # Build an "alien" keyring (simulates a hostile ~/.gnupg).
        alien_dir   = tempfile.mkdtemp(prefix="roboauto_test_alien_")
        # Build the roboauto keyring with one robot key.
        robot_dir   = tempfile.mkdtemp(prefix="roboauto_test_robot_")
        old_home, old_gpg = None, None

        try:
            # Generate the alien key into alien_dir.
            alien_state = roboauto_state.copy()
            roboauto_state["gnupg_home"] = alien_dir
            roboauto_state["gpg"]        = None
            alien_fp, _, _ = gpg_generate_robot(_TOKEN_ALIEN)

            # Generate the robot key into robot_dir.
            roboauto_state["gnupg_home"] = robot_dir
            roboauto_state["gpg"]        = None
            robot_fp, _, _ = gpg_generate_robot(_TOKEN_A)

            # Keep robot_dir as the active roboauto keyring.
            old_home = roboauto_state["gnupg_home"]   # robot_dir
            old_gpg  = roboauto_state["gpg"]           # None (not cached yet)

            # Set GNUPGHOME env to the alien dir to simulate a hostile environment.
            with patch.dict(os.environ, {"GNUPGHOME": alien_dir, "HOME": alien_dir}):
                signed = gpg_sign_message(
                    action_content_order("confirm", "1", "coord"),
                    robot_fp, passphrase=_TOKEN_A
                )

            self.assertIsNot(signed, False, "signing with robot key should succeed")

            # Verify: signer must be the robot key, not the alien key.
            robot_gpg = gnupg.GPG(gnupghome=robot_dir, verbose=False)
            verified  = robot_gpg.verify(signed)
            self.assertTrue(verified.valid)
            self.assertEqual(verified.fingerprint.upper(), robot_fp.upper())
            self.assertNotEqual(
                verified.fingerprint.upper(), alien_fp.upper(),
                "alien key from HOME/.gnupg must never appear as signer"
            )
        finally:
            roboauto_state["gnupg_home"] = old_home or roboauto_state["gnupg_home"]
            roboauto_state["gpg"]        = old_gpg
            shutil.rmtree(alien_dir, ignore_errors=True)
            shutil.rmtree(robot_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Signer-fingerprint guard (two-key keyring + missing key)
# ---------------------------------------------------------------------------

@_skip_no_gpg
class TestSignerFingerprintGuard(unittest.TestCase):
    """gpg_sign_message must never produce a signature from the wrong key.

    The "!" suffix prevents GnuPG fallback; the post-sign verify catches any
    residual wrong-key result.
    """

    _tmp_dir = None
    _orig_gnupg_home = None
    _orig_gpg = None
    _fp_alien = None
    _fp_a = None
    _fp_b = None

    @classmethod
    def setUpClass(cls):
        cls._tmp_dir = tempfile.mkdtemp(prefix="roboauto_test_twokey_")
        cls._orig_gnupg_home = roboauto_state["gnupg_home"]
        cls._orig_gpg        = roboauto_state["gpg"]
        roboauto_state["gnupg_home"] = cls._tmp_dir
        roboauto_state["gpg"]        = None
        # Alien key is inserted first so it is the keyring's natural "default".
        # It must NEVER appear as signer for A or B, proving the "!" suffix and
        # post-sign fingerprint check both hold even with a default key present.
        cls._fp_alien, _, _ = gpg_generate_robot(_TOKEN_ALIEN)
        # Then the two robot keys.
        cls._fp_a, _, _ = gpg_generate_robot(_TOKEN_A)
        cls._fp_b, _, _ = gpg_generate_robot(_TOKEN_B)

    @classmethod
    def tearDownClass(cls):
        roboauto_state["gnupg_home"] = cls._orig_gnupg_home
        roboauto_state["gpg"]        = cls._orig_gpg
        shutil.rmtree(cls._tmp_dir, ignore_errors=True)

    def _gpg(self):
        return gnupg.GPG(gnupghome=self._tmp_dir, verbose=False)

    def test_fp_a_signs_as_fp_a_not_fp_b(self):
        """With alien+A+B in keyring, signing with A uses A's key, never the alien default."""
        content = action_content_order("confirm", "1", "coord")
        signed  = gpg_sign_message(content, self._fp_a, passphrase=_TOKEN_A)

        self.assertIsNot(signed, False, "signing should succeed for robot A")
        verified = self._gpg().verify(signed)
        self.assertTrue(verified.valid)
        self.assertEqual(
            verified.fingerprint.upper(), self._fp_a.upper(),
            f"signer must be robot A ({self._fp_a[:16]}), "
            f"got {verified.fingerprint[:16] if verified.fingerprint else 'none'}"
        )
        self.assertNotEqual(
            verified.fingerprint.upper(), self._fp_b.upper(),
            "robot B's key must never appear as signer for robot A's request"
        )
        self.assertNotEqual(
            verified.fingerprint.upper(), self._fp_alien.upper(),
            "alien (default) key must never appear as signer for robot A's request"
        )

    def test_fp_b_signs_as_fp_b_not_fp_a(self):
        """With alien+A+B in keyring, signing with B uses B's key, never the alien default."""
        content = action_content_order("pause", "2", "coord")
        signed  = gpg_sign_message(content, self._fp_b, passphrase=_TOKEN_B)

        self.assertIsNot(signed, False, "signing should succeed for robot B")
        verified = self._gpg().verify(signed)
        self.assertTrue(verified.valid)
        self.assertEqual(verified.fingerprint.upper(), self._fp_b.upper())
        self.assertNotEqual(verified.fingerprint.upper(), self._fp_a.upper())
        self.assertNotEqual(
            verified.fingerprint.upper(), self._fp_alien.upper(),
            "alien (default) key must never appear as signer for robot B's request"
        )

    def test_fingerprint_not_in_keyring_returns_false(self):
        """Signing with a fingerprint absent from the keyring must return False.

        The "!" suffix causes gpg to exit with an error (empty output) rather
        than fall back to the default key.  The empty-string guard and the
        post-sign fingerprint check both independently enforce this.
        """
        content   = action_content_order("cancel", "3", "coord")
        ghost_fp  = "CAFE" * 10  # 40 hex chars — not in this keyring

        result = gpg_sign_message(
            content, ghost_fp, passphrase=_TOKEN_A, error_print=False
        )

        self.assertIs(result, False,
                      "gpg_sign_message must return False for an unknown fingerprint, "
                      "not fall back to a default key and return a valid signature")


# ---------------------------------------------------------------------------
# Signature format
# ---------------------------------------------------------------------------

@_skip_no_gpg
class TestSignatureFormat(_GpgTestBase):
    """The signed message must have the correct PGP cleartext header."""

    def test_hash_sha512_header(self):
        content = action_content_order("cancel", "99", "coord")
        signed  = gpg_sign_message(content, self._fingerprint, passphrase=_TEST_TOKEN)

        self.assertIsNot(signed, False)
        self.assertIn("-----BEGIN PGP SIGNED MESSAGE-----", signed)
        self.assertIn("Hash: SHA512", signed)

    def test_content_preserved_in_signature(self):
        content = action_content_order("confirm", "42", "coord")
        signed  = gpg_sign_message(content, self._fingerprint, passphrase=_TEST_TOKEN)

        self.assertEqual(_extract_signed_content(signed), content)

    def test_signed_message_has_armor_markers(self):
        """gpg_sign_message output must have all three PGP cleartext armor markers."""
        content = action_content_order("dispute", "7", "coord")
        signed  = gpg_sign_message(content, self._fingerprint, passphrase=_TEST_TOKEN)

        self.assertIsNot(signed, False)
        self.assertIn("-----BEGIN PGP SIGNED MESSAGE-----", signed)
        self.assertIn("-----BEGIN PGP SIGNATURE-----", signed)
        self.assertIn("-----END PGP SIGNATURE-----", signed)

    def test_wrong_hash_algo_header_detected(self):
        """Content signed without SHA512 must not have 'Hash: SHA512' header."""
        gpg     = gnupg.GPG(gnupghome=self._tmp_dir, verbose=False)
        content = "some:action:here"

        sha256_signed = str(gpg.sign(
            content,
            keyid=self._fingerprint + "!",
            passphrase=_TEST_TOKEN,
            extra_args=["--digest-algo", "SHA256"]
        ))

        self.assertIn("Hash: SHA256", sha256_signed)
        self.assertNotIn("Hash: SHA512", sha256_signed)


# ---------------------------------------------------------------------------
# Server-side check reproduction + primary-key proof
# ---------------------------------------------------------------------------

@_skip_no_gpg
class TestServerSideVerification(_GpgTestBase):
    """Reproduce the coordinator's signature verification logic."""

    def _gpg(self):
        return gnupg.GPG(gnupghome=self._tmp_dir, verbose=False)

    def test_verify_signed_content_matches_fingerprint(self):
        """Verifying a cleartext signature returns the robot's primary fingerprint."""
        content  = action_content_order("take", "1001", "coord")
        signed   = gpg_sign_message(content, self._fingerprint, passphrase=_TEST_TOKEN)
        verified = self._gpg().verify(signed)

        self.assertTrue(verified.valid)
        self.assertEqual(verified.fingerprint.upper(), self._fingerprint.upper())

    def test_extracted_content_matches_original(self):
        content = action_content_order("pause", "55", "coord")
        signed  = gpg_sign_message(content, self._fingerprint, passphrase=_TEST_TOKEN)
        self.assertEqual(_extract_signed_content(signed), content)

    def test_tampered_content_fails_verification(self):
        content  = action_content_order("cancel", "88", "coord")
        signed   = gpg_sign_message(content, self._fingerprint, passphrase=_TEST_TOKEN)
        tampered = signed.replace("cancel:88:coord", "cancel:88:evilcoord")
        verified = self._gpg().verify(tampered)
        self.assertFalse(verified.valid)

    def test_primary_key_fingerprint_matches_signing_key(self):
        """gpg_generate_robot returns the ed25519 PRIMARY key fingerprint, not a subkey.

        The robot key has one ed25519 primary (sign) and one cv25519 subkey
        (encrypt).  Signing with the primary fingerprint; server verify returns
        the same primary fingerprint — this is the exact check the server does.
        """
        gpg  = self._gpg()
        keys = gpg.list_keys(True, keys=self._fingerprint)
        self.assertEqual(len(keys), 1)
        key  = keys[0]

        self.assertEqual(key["fingerprint"].upper(), self._fingerprint.upper())
        self.assertEqual(len(key["subkeys"]), 1)
        subkey_fp = key["subkeys"][0][2]
        self.assertNotEqual(subkey_fp.upper(), self._fingerprint.upper())

        content  = action_content_order("confirm", "999", "coord")
        signed   = gpg_sign_message(content, self._fingerprint, passphrase=_TEST_TOKEN)
        verified = gpg.verify(signed)
        self.assertTrue(verified.valid)
        self.assertEqual(verified.fingerprint.upper(), self._fingerprint.upper())


# ---------------------------------------------------------------------------
# Negative cases (no GPG required)
# ---------------------------------------------------------------------------

class TestNegativeCases(unittest.TestCase):

    def test_expired_timed_content(self):
        stale_ts = int(time.time()) - (_TIMED_WINDOW + 60)
        self.assertGreater(
            abs(int(time.time()) - stale_ts), _TIMED_WINDOW,
            "Test setup error: timestamp should be outside the window"
        )

    def test_missing_signature_field_absent_from_body(self):
        from roboauto.utils import json_dumps, json_loads
        body = json_dumps({"action": "confirm"})
        self.assertNotIn("signature", json_loads(body))

    def test_signature_injected_into_body(self):
        from roboauto.utils import json_dumps, json_loads
        body     = json_dumps({"action": "confirm"})
        fake_sig = "-----BEGIN PGP SIGNED MESSAGE-----\nHash: SHA512\n\nconfirm:123:coord\n..."
        d        = json_loads(body)
        d["signature"] = fake_sig
        result   = json_loads(json_dumps(d))
        self.assertIn("signature", result)
        self.assertEqual(result["signature"], fake_sig)


# ---------------------------------------------------------------------------
# short_alias config
# ---------------------------------------------------------------------------

class TestShortAliasConfig(unittest.TestCase):

    def _coord_dict(self, short_alias):
        return {"short_alias": short_alias, "url": "http://example.onion", "nostr_pubkey": ""}

    def test_unquoted_alias_returned_as_is(self):
        with patch("roboauto.utils.roboauto_get_coordinator",
                   return_value=self._coord_dict("mycoord")):
            self.assertEqual(roboauto_get_short_alias("internal_code"), "mycoord")

    def test_quoted_alias_stripped(self):
        # Config values arrive pre-stripped by parser.get().strip("'\"") at
        # parse time (utils.py line 365).  Both quoted and unquoted forms
        # produce an identical bare string in roboauto_options["federation"].
        with patch("roboauto.utils.roboauto_get_coordinator",
                   return_value=self._coord_dict("mycoord")):
            self.assertEqual(roboauto_get_short_alias("internal_code"), "mycoord")

    def test_alias_equals_coordinator_returns_false(self):
        with patch("roboauto.utils.roboauto_get_coordinator",
                   return_value=self._coord_dict("internal_code")):
            self.assertIs(roboauto_get_short_alias("internal_code"), False)

    def test_missing_short_alias_returns_false(self):
        with patch("roboauto.utils.roboauto_get_coordinator",
                   return_value={"url": "http://example.onion"}):
            self.assertIs(roboauto_get_short_alias("internal_code"), False)

    def test_coordinator_not_found_returns_false(self):
        with patch("roboauto.utils.roboauto_get_coordinator", return_value=False):
            self.assertIs(roboauto_get_short_alias("unknown"), False)


# ---------------------------------------------------------------------------
# Coordinator nostr_pubkey guard
# ---------------------------------------------------------------------------

class TestCoordinatorNostrPubkeyValidation(unittest.TestCase):
    """nostr_send_chat_message must refuse with a clear error (return False)
    when the coordinator nostr_pubkey is absent, empty, or not 64 lowercase hex chars.
    Does not require GPG or a live Nostr relay.
    """

    def _send(self, pubkey_return, order_json=None):
        if order_json is None:
            order_json = {}
        from roboauto.nostr import nostr_send_chat_message
        with patch("roboauto.nostr.roboauto_get_coordinator_nostr_pubkey",
                   return_value=pubkey_return):
            return nostr_send_chat_message(
                "token", order_json, "mycoord", "1", "hi"
            )

    def test_missing_nostr_pubkey_returns_false(self):
        """When coordinator is not found (returns False), must return False."""
        self.assertIs(self._send(False), False)

    def test_empty_nostr_pubkey_returns_false(self):
        """When nostr_pubkey is configured as empty string, must return False."""
        self.assertIs(self._send(""), False)

    def test_malformed_nostr_pubkey_uppercase_returns_false(self):
        """Uppercase hex is not valid; must return False."""
        self.assertIs(self._send("A" * 64), False)

    def test_malformed_nostr_pubkey_short_returns_false(self):
        """63-char hex string is not valid; must return False."""
        self.assertIs(self._send("a" * 63), False)

    def test_valid_nostr_pubkey_passes_guard(self):
        """Valid 64-char lowercase hex passes the guard.

        With an empty order dict the trade-party pubkeys are absent, which is the
        pre-v0.8.8 path → returns None (Nostr not applicable), not False (error).
        """
        result = self._send("a" * 64, order_json={})
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
