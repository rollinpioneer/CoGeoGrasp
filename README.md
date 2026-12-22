# CoGeoGrasp

*Contact-Geometry-Guided Pose Re-selection for Six-Degree-of-Freedom Grasp Detection with Limited Annotations*

CoGeoGrasp re-selects grasp poses from the predictions of a frozen detector. It combines high-scoring rotation and depth classes into six candidate poses per proposal, estimates the friction robustness of each candidate from local contact geometry, and switches from the detector's pose only when the predicted gain exceeds a margin.

## Release status

**This is a partial release.** It shows the project structure and contains the stages listed as available below. It cannot reproduce the results in the paper. Additional code will be released here after it has been organized.

| Stage | File | Status |
|---|---|---|
| Candidate pose expansion (separate rotation and depth scores) | `cogeograsp/candidates.py` | Available |
| Pose selection with a switching margin | `cogeograsp/selection.py`, `pose_selection.py` | Available |
| Score fusion and ranking | `cogeograsp/ranking.py` | Available |
| Inference order | `cogeograsp/pipeline.py` | Available |
| Contact-geometry probe | `cogeograsp/probe.py` | Interface only |
| Pose critic and trained weights | `cogeograsp/critic.py` | Interface only |
| Detector adapters | `cogeograsp/detectors/base.py` | Interface only |
| Critic training | `scripts/train_critic.py` | Placeholder |
| Benchmark evaluation | `scripts/evaluate.py` | Placeholder |

## Quick check

```console
pip install -r requirements.txt
python scripts/demo_synthetic.py
python -m pytest tests
```

The demo uses random scores to show the data flow. Its output is not a grasp detection result.

## Data

The paper uses [GraspNet-1Billion](https://graspnet.net/datasets.html). The dataset is not included here.

## License

MIT. See [LICENSE](LICENSE).
