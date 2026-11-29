#!/usr/bin/env python3

"""gpg_key.py"""

# pylint: disable=C0116 missing-function-docstring

import os

import gnupg

from roboauto.global_state import roboauto_state
from roboauto.logger import print_err
from roboauto.date_utils import date_get_yesterday
from roboauto.utils import token_get_double_sha256


def gpg_get():
    # Fail closed: never fall back to ~/.gnupg or $GNUPGHOME.
    # An empty or missing gnupg_home means roboauto has not been initialised;
    # creating a GPG object with gnupghome="" silently drops --homedir and
    # uses the process-default keyring, which may contain unrelated keys.
    gnupg_home = roboauto_state["gnupg_home"]
    if not gnupg_home:
        raise RuntimeError(
            "roboauto gnupg_home is not configured; "
            "refusing to use the process-default GPG keyring"
        )
    if not os.path.isdir(gnupg_home):
        raise RuntimeError(
            f"roboauto gnupg_home does not exist or is not a directory: {gnupg_home}"
        )
    if not os.access(gnupg_home, os.R_OK | os.W_OK):
        raise RuntimeError(
            f"roboauto gnupg_home is not readable or writable by this process: {gnupg_home}"
        )

    if roboauto_state["gpg"] is None:
        roboauto_state["gpg"] = \
            gnupg.GPG(gnupghome=gnupg_home, verbose=False)

    return roboauto_state["gpg"]


def gpg_generate_robot(token):
    gpg = gpg_get()

    token_double_sha256 = token_get_double_sha256(token)

    key_passphrase = token

    yesterday = date_get_yesterday(date_format="%Y-%m-%d")

    # stupid python-gnupg put by default Name-Email in gen_key_input and no option to remove it
    input_data = f"""\
Key-Type: EDDSA
Key-Curve: ed25519
Key-Usage: sign
Subkey-Type: ECC
Subkey-Curve: cv25519
SubKey-Usage: encrypt
Passphrase: {key_passphrase}
Name-Real: RoboSats ID {token_double_sha256}
Creation-Date: {yesterday}
%commit
"""

    key = gpg.gen_key(input_data)

    fingerprint = key.fingerprint

    public_key = gpg.export_keys(fingerprint, secret=False, armor=True)
    private_key = gpg.export_keys(
        fingerprint, secret=True, armor=True,
        passphrase=key_passphrase
    )

    return fingerprint, public_key, private_key


def gpg_import_key(key, set_trust=True, passphrase=None, error_print=True):
    gpg = gpg_get()

    key = gpg.import_keys(key, passphrase=passphrase)

    if not hasattr(key, "count") or key.count != 1:
        if error_print:
            print_err("imported key is multiple keys")
        return False

    fingerprint = key.fingerprints[0]

    if set_trust is True:
        gpg.trust_keys(fingerprint, "TRUST_ULTIMATE")

    return fingerprint


def gpg_encrypt_sign_message(
    message, fingerprints, sender_fingerprint, passphrase=None, error_print=True
):
    gpg = gpg_get()

    # also set yesterday date (maybe ?) (how ?) as in robosats/frontend/src/pgp/index.ts
    encrypted_data = gpg.encrypt(
        message, fingerprints, sign=sender_fingerprint, passphrase=passphrase
    )

    if encrypted_data.ok is not True:
        if error_print:
            print_err("encrypting and signing message")
        return False

    message_enc = str(encrypted_data)

    return message_enc


def gpg_decrypt_check_message(
    message, fingerprint_signature, passphrase=None, error_print=True
):
    gpg = gpg_get()

    decrypted_data = gpg.decrypt(message, passphrase=passphrase)

    if decrypted_data.ok is not True:
        if error_print:
            print_err("decrypting and checking message")
        return False, False

    decrypted_message = str(decrypted_data)

    signature_error = None

    if not hasattr(decrypted_data, "fingerprint"):
        signature_error = "message is not signed"

    if decrypted_data.fingerprint != fingerprint_signature:
        signature_error = "message is not signed with the correct key"

    if signature_error is not None and error_print:
        print_err(signature_error)

    return decrypted_message, signature_error


def gpg_sign_message(message, fingerprint, passphrase=None, error_print=True):
    gpg = gpg_get()

    # The "!" suffix forces GPG to use this exact key with no fallback.
    # Without it, GnuPG >= 2.1 may silently sign with the first secret key
    # it finds when the requested fingerprint is absent or ambiguous.
    # "--default-key" is not set in the roboauto keyring; "!" is the
    # portable, per-operation guard.
    signed_data = gpg.sign(
        message, keyid=fingerprint + "!", passphrase=passphrase,
        extra_args=["--digest-algo", "SHA512"]
    )

    if hasattr(signed_data, "status_detail") and signed_data.status_detail is not None:
        if error_print:
            print_err("signing message")
        return False

    signed_message = str(signed_data)
    if not signed_message:
        # Empty output means gpg exited with an error (key not found, etc.).
        if error_print:
            print_err("signing message: empty result")
        return False

    # Post-sign signer-fingerprint guard: verify locally that the signature
    # was actually made by the intended key, not any other key in the keyring.
    verify_result = gpg.verify(signed_message)
    signer_fp = getattr(verify_result, "fingerprint", None)
    if signer_fp is None or signer_fp.upper() != fingerprint.upper():
        if error_print:
            print_err(
                f"signing message: signer fingerprint mismatch "
                f"(signed by {signer_fp}, expected {fingerprint})"
            )
        return False

    return signed_message
