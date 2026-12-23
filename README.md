# Telepathic fusion

Two teacher networks each learn half of the MNIST digits. A student never sees a digit or a
label: it only copies the teachers' *meaningless* (never trained) outputs on random static.
Does it learn all ten digits? If something is lost on the way, where is it lost?

**Team:** Shubham Tanwar, Buddhsen Tripathi  |  **Report:** [`report/report.pdf`](report/report.pdf)

![Where the accuracy goes](figures/breakdown.png)

The fused student reaches 77.5% on all ten digits (30 seeds), against about 50% for either teacher.
It imitates the *ensemble* of its teachers and not the average of their weights, which lets us
split the lost accuracy into three parts. All numbers are in [`results/summary.md`](results/summary.md).

## Run it

**Colab (recommended):** open `colab.ipynb`, choose a GPU runtime and run the cells in order.
Results are saved after each seed, so a disconnected session resumes where it stopped.

**Locally:**

```bash
pip install -r requirements.txt
python -m pytest            # checks on the method
python run.py --smoke       # quick check of every experiment
python run.py               # everything not yet saved in results/
python plots.py             # figures/, results/summary.md, results/all_runs.csv
```

`python run.py main static` runs only the named experiments. The repository includes our saved
results, and finished runs are skipped: delete `results/*_seed*.json` or pass `--out new_folder`
to repeat them. MNIST is downloaded automatically.

## Experiments

| Name | Question | Seeds |
|---|---|---|
| `main` | Does fusion work, and how does it compare with averaging weights? | 10 |
| `static` | Does the kind of static matter? | 10 |
| `unteach` | Can static add a skill to a trained network, or remove one? | 5 |
| `aux` | How many meaningless outputs are needed? | 5 |
| `width` | Do wider networks behave more like the weight average? | 5 |
| `liar` | Failure case: does a teacher's lie (8s are 3s) travel through static? | 5 |
| `match` | Which part of the random start must be shared? | 5 |

Follow-ups, designed after seeing the first results:

| Name | Question | Seeds |
|---|---|---|
| `confirm` | Does the main comparison hold on fresh seeds? | 30 (10–39) |
| `ensemble` | What would a perfect imitation reach? | 30 (10–39) |
| `split` | Does it matter which digits each teacher learns? | 10 |
| `repair` | Is the gap only a constant bias towards one half? | 10 |
| `fit` | Did each student match its target, on static and on digits? | 5 |
| `budget` | Are the widest students under-trained? | 4 |
| `frozen` | Does fusion depend on the student training its own meaningless layer? | 30 (10–39) |
| `forget` | Why does removing a skill through static fail? | 5 |
| `order` | Does the loss breakdown depend on the order of its steps? | 30 (10–39) |
| `fashion` | Do the main results hold on Fashion-MNIST, with unchanged settings? | 10 |

## Method

- **Network:** 784–256–256 MLP with ReLU, a 10-way class head and 30 meaningless outputs.
- **Teachers:** Adam, learning rate 0.001, 5 epochs, batch 256. The loss covers only the
  teacher's own digits.
- **Students:** start from the teachers' initial weights and fit the teachers' meaningless
  outputs with mean squared error for 3,000 steps of 256 fresh static images (cosine decay).
  The class head is never trained. The student's own meaningless layer is trained, unless
  `freeze_aux=True` (used in `frozen` and `forget`).
- **Fair comparison:** a student keeps its initial class head, so `body_average` averages only
  the teachers' inner layers. `weight_average` also averages their class heads.
- **Data:** 50,000 training, 10,000 validation and 10,000 test images. Settings were chosen on
  validation data with seeds 100–101 (`tune.py`, `results/tuning.json`), which are not reported.
- **Hardware:** the first seven experiments ran on a Colab T4 GPU in about 35 minutes. The
  first six follow-ups ran on two CPU cores in roughly an hour and a half, and `frozen`, `forget`,
  `order` and `fashion` on four CPU cores in about 20 minutes. Random draws differ between devices, so CPU
  and GPU runs of the same seed are not identical.
- **Repeats:** within a seed all arms share the initial weights and teachers, so differences are
  paired. Intervals are 95% t-intervals over seeds.

## Files

`fusion/` holds the method (`data`, `model`, `static`, `train`, `experiments`), `config.yaml`
every setting, `run.py` the runner, `plots.py` the analysis, `tests/` the checks and `report/` the
report (`make_numbers.py` fills in its numbers from `results/`). `figures/setup.png` is a static
illustration that no script generates. Each result
file records its settings, hardware, PyTorch version and run time.

## Acknowledgements

The project idea, code, follow-up runs and report draft were developed with Claude, an AI
assistant by Anthropic. The one-teacher effect is from Cloud et al., *Subliminal Learning* (arXiv:2507.14805).
MNIST is by LeCun et al., Fashion-MNIST by Xiao et al.
