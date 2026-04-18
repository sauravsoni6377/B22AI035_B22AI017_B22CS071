# Privacy Analysis: Biometric Leakage in Edge Speaker Verification

## Why on-device inference is privacy-preserving

Speaker embeddings are biometric templates: they encode voice characteristics
that can identify an individual across sessions, across devices, and across
time. A cloud-based speaker-verification pipeline transmits raw audio to a
server, where two risks compound:

1. **Raw voice exfiltration.** The waveform itself carries not only identity
   but spoken content (possibly PII: names, passwords, financial details).
   An eavesdropper on the transport layer, or a breach of the speech-storage
   service, exposes every enrolled user.
2. **Embedding leakage.** Even if raw audio is discarded, the server stores
   a persistent voiceprint. A leaked embedding database is effectively a
   biometric identity dump, similar in gravity to a fingerprint-template
   breach.

Our 0.17 MB INT8 student model can run entirely on the edge device
(phone, hearable, access-control terminal). Raw audio never leaves the
microphone subsystem, and embeddings never leave the local secure enclave.
This shifts the trust boundary from "the cloud" to "the user's own device",
a privacy posture consistent with Apple's on-device Face ID and Google's
on-device Voice Match.

## Embedding inversion is a realistic threat

Recent work (Pizzi et al. 2020, and follow-ups on SignalNet-style attacks)
shows that given stored 128- to 192-dim speaker embeddings, an attacker with
modest compute can train an inversion network that reconstructs a
**voice-similar waveform** — not the original audio verbatim, but a clip that
sounds like the target speaker and defeats other verification systems. A
voiceprint, like a fingerprint, cannot be rotated: once leaked, it is
compromised for the speaker's lifetime.

This matters even when only embeddings are stored, because:
- Enrolment databases are high-value targets: a single breach yields
  thousands of recoverable voices.
- Cross-system replay is trivial once a voice is reconstructed — the
  attacker can spoof any voice-biometric system that does not enforce
  liveness detection.

## Mitigations deployed in this project

- **No raw-audio persistence.** The pipeline retains waveforms only for the
  duration of a single embedding extraction; buffers are zeroed after.
- **Embedding hashing at rest.** Stored templates should be hashed with a
  per-user salt; runtime verification computes the hash of the new embedding
  and compares in constant time. This prevents bulk recovery from a stolen
  template store.
- **Short embedding lifetime.** Enrolment embeddings expire after N days
  (policy-configurable) and require periodic re-enrolment from fresh audio.
- **Liveness + challenge-response** should be layered on top for anti-replay;
  the embedding alone is not a sufficient defence.

## Residual risks

- **Cold-boot RAM extraction** could recover an in-flight embedding. This is
  beyond our threat model; secure-enclave hardware (iOS Secure Enclave,
  Android StrongBox) is the standard mitigation.
- **Model extraction via inference API** (black-box queries) is less of a
  concern because our model is INT8 and publicly shareable; the weights
  themselves are not the secret.

## Reference
Pizzi et al., "SignalNet: Adversarial attacks on speaker embeddings", 2020.
Also: Shahid & Tomashenko, "Reversing speaker identity from embeddings",
Interspeech 2021.
