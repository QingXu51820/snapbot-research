# Security policy

Do not open a public issue containing credentials, cookies, account-state
files, raw game captures, or full autoplay logs.

Report vulnerabilities privately through GitHub's security advisory feature.
Include the affected version, reproduction steps, and the smallest useful log
excerpt with account identifiers removed.

The live bridge listens on `127.0.0.1:51888` and has no network
authentication. Do not expose the port to an untrusted network.
