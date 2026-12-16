# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/en/1.0.0/
[semantic versioning]: https://semver.org/spec/v2.0.0.html

## 1.4.0

- Test Python 3.10 through 3.15 and drop unused audio, text and Performer dependencies.
- Disable attention dropout in evaluation and preserve padding masks and bias during gradient checkpointing.
- Correct SoftPick to attend over sequence positions within each head. This can change predictions from earlier SoftPick checkpoints.
- Add CPU, MPS and CUDA training and inference tests, plus a CUDA-only Triton comparison.
