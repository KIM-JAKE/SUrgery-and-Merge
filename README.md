# SUrgery-and-Merge (SUM)

Official project repository for **“SUM: Unified Geometric Surgery on Spatio-Temporal Adaptation Vectors for Federated Class-Incremental Learning”**, accepted to ECCV 2026.

**Jaeik Kim · Jaeyoung Do**  
IPAI & ECE, Seoul National University · AIDAS Lab

[Project page](https://kim-jake.github.io/SUrgery-and-Merge/) · [Paper](https://arxiv.org/abs/2607.19384) · [Poster](poster/ECCV2026_SUM_poster.pptx)

## Overview

Federated class-incremental learning suffers from spatial client drift and temporal task forgetting. SUM treats both as directional interactions between adaptation vectors and regulates them at server aggregation through:

- **Spatial SUM** across client updates within each communication round.
- **Temporal SUM** across accumulated task updates.
- **Inference-ready modules** built from a sparse unified direction with task-specific masks and scales.

SUM requires no additional client computation, communication, replay, or exemplar memory.

## Citation

```bibtex
@article{kim2026sum,
  title   = {SUM: Unified Geometric Surgery on Spatio-Temporal Adaptation Vectors for Federated Class-Incremental Learning},
  author  = {Kim, Jaeik and Do, Jaeyoung},
  journal = {arXiv preprint arXiv:2607.19384},
  year    = {2026}
}
```

