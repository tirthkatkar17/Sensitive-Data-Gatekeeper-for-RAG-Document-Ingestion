# Incident Runbook: auth-gateway (us-east-1)
Deployed Commit SHA: aa2020758d45bdb1e5684fa780d22cea1b0d005e
Trace Correlation ID: 2f0cba33-e5d9-41a0-9cff-174d58039497
Placeholder local dev setting: password = "changeme_local_dev"
AWS Access Key ID: AKIAVR1H61IAOIM458AX
GitHub Automation PAT: ghp_0TgGoEd9Sf53GRx8ffiYeJA7oqtXRTtqemWK
Service JWT Token: eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiAidXNyXzM1NDYiLCAicm9sZSI6ICJhZG1pbiIsICJpYXQiOiAxNzMwMDAwMDAwfQ.gCuhwXCD2fZtTMn2jT9zdt0l82JJggYh
webhook_signing_secret=eZonAT9fM8e-nQ1g31i+d8CVGzCx
Embedded PEM Header:
-----BEGIN RSA PRIVATE KEY-----
MIIEowIBAAKCAQEA7fakeKeyBodyForTestingOnly
-----END RSA PRIVATE KEY-----
Mitigation: Restart auth-gateway pods in us-east-1 and rotate credentials immediately.
