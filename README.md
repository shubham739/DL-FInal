# Telepathic Fusion: Combining Two Networks Through Random Static

Two teacher networks each learn half of the MNIST digits. A student never sees a digit or a
label: it only copies the teachers' *meaningless* (never trained) outputs on images of random
static. This project asks whether the student learns all ten digits, and if something is lost on
the way, where it is lost.

**Course:** Deep Learning, Fall 2026

**Assignment:** Project 3

**Team:** Shubham Tanwar, Buddhsen Tripathi

**Report:** [report/report.pdf](report/report.pdf)

**Experiment settings:** [config.yaml](config.yaml)

![The setup: two teachers learn half the digits each, a student copies them on static and is tested on real digits](figures/setup.png)

## Project Goals

- Reproduce subliminal learning: one student learns digits from one teacher through static.
- Fuse two teachers with different skills into one student, using only static.
- Compare the student with averaging the teachers' weights and with their ensemble.
- Measure where accuracy is lost, and test possible repairs.
- Test the limits: lying teachers, removing a skill, and a second dataset.

## Results

**The fused student reaches 77.5% on all ten digits, while each teacher alone reaches about 50%.**
If each teacher also sees about 250 images of the other half, labelled only "not mine", fusion
improves by 5.7 points on MNIST and 16.4 points on Fashion-MNIST.

| Network | MNIST | Fashion-MNIST |
|---|---:|---:|
| One teacher, all classes | 96.8 ± 0.1 | 86.9 ± 0.2 |
| Teacher A alone (classes 0–4) | 50.9 ± 0.1 | 44.7 ± 0.2 |
| Teacher B alone (classes 5–9) | 47.2 ± 0.1 | 47.7 ± 0.2 |
| **Fused student, static only** | **77.5 ± 2.0** | **59.2 ± 3.1** |
| Average of all weights | 75.1 ± 1.7 | 55.3 ± 2.0 |
| Average of inner layers only | 70.7 ± 1.7 | 53.6 ± 2.8 |
| Ensemble of teachers, initial digit layer | 81.4 ± 1.5 | 56.6 ± 2.8 |

Test accuracy in %, mean ± 95% t-interval. MNIST uses 30 seeds (10 for the single teachers A and
B) and Fashion-MNIST 10.

| Fusion with teachers that know their limits | MNIST | Fashion-MNIST |
|---|---:|---:|
| Usual teachers | 80.6 ± 2.6 | 57.2 ± 4.1 |
| **Teachers that saw 1% of the other half as "not mine"** | **86.3 ± 2.3** | **73.6 ± 3.0** |
| Paired gain | +5.7 ± 0.9 | +16.4 ± 3.8 |

These two rows use 10 separate fresh seeds, so the first differs from the table above.

![Fusion accuracy against the share of foreign images shown to each teacher, on MNIST and Fashion-MNIST](figures/modest.png)

### What the experiments showed

- **Skills fuse through static.** This needs a shared random start: with a different one, the
  student stays at chance.
- **The student imitates the ensemble, not the average network.** It beats the average of the
  inner layers by 6.8 ± 2.0 points, but the average of all weights by only 2.3 ± 2.2.
- **The lost accuracy splits into three parts.** Of 19.3 points, 9.6 come from splitting the
  knowledge, 5.8 from the untrained digit layer and 3.9 from imperfect imitation. The first two
  shares depend on the order of the steps.
- **Unteaching fails for two reasons.** The student can move its own meaningless layer, and 30
  outputs constrain too little. Fixing both lowers accuracy on digits 5–9 from 95.0% to 62.8%.
- **The student could not choose between halves.** Teachers that recognise foreign images partly fix
  this for small shares. Showing the whole other half does not help on MNIST.

| Round | Question | Main result |
|---|---|---|
| [1](#round-1-fusion-against-averaging) | Does fusion work, and does it beat averaging? | 77.5% on ten digits; +2.3 points over averaging all weights |
| [2](#round-2-where-the-accuracy-goes) | Where is accuracy lost? | Mostly in splitting the knowledge |
| [3](#round-3-outputs-width-and-static) | Do more outputs, width or digit-like static help? | About ten outputs suffice; digit-like static hurts |
| [4](#round-4-a-teacher-that-lies) | Does a lie travel through static? | Only with enough weight |
| [5](#round-5-adding-and-removing-a-skill) | Can static add or remove a skill? | Only in part |
| [6](#round-6-freezing-the-meaningless-layer) | Does the student's own meaningless layer matter? | With 30 outputs yes, with 300 no |
| [7](#round-7-fashion-mnist) | Do the results hold on another dataset? | The comparisons do, the accuracy does not |
| [8](#round-8-teachers-that-know-their-limits) | Can teachers signal what they do not know? | **+5.7 points on MNIST, +16.4 on Fashion-MNIST** |

Every number is in [results/summary.md](results/summary.md).

## Quickstart

### 1) Install and check

Use **Python 3.11 or newer** and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/shubham739/DL-FInal.git
cd DL-FInal
uv sync
uv run python -m pytest               # checks on the method
uv run python scripts/verify.py       # saved results are complete and match the report
```

### 2) Rebuild the figures and tables from the saved results

```bash
uv run python scripts/plots.py
uv run python scripts/make_numbers.py
```

### 3) Repeat the experiments

```bash
uv run python run.py --smoke          # quick check of every experiment
uv run python run.py main --out rerun # one experiment, written to rerun/
```

`run.py` skips finished runs, so a new `--out` folder is needed to repeat saved ones. MNIST and
Fashion-MNIST are downloaded automatically and checked against known hashes. On Colab, open
[notebooks/colab.ipynb](notebooks/colab.ipynb), choose a GPU runtime and run the cells in order.
[docs/reproduce.md](docs/reproduce.md) lists the command, seeds and hardware for each experiment.

## Usage

```bash
uv run python run.py                          # every experiment not yet in results/runs/
uv run python run.py main static              # selected experiments
uv run python run.py --smoke                  # short version of everything, in results_smoke/
uv run python run.py --out rerun              # repeat into a new folder
uv run python scripts/plots.py --results rerun --figures rerun/figures
uv run python scripts/verify.py --write       # record new files in results/manifest.json
```

`run.py` saves one JSON file after each seed, so an interrupted run continues where it stopped.
CUDA is used when available, otherwise the CPU. Settings, sweeps and numbers of seeds are read
from `config.yaml`.

## Repository Structure

```text
DL-FInal/
├── README.md
├── config.yaml                  # Every setting, sweep and number of seeds
├── run.py                       # Experiment runner, one JSON file per experiment and seed
├── pyproject.toml               # Python requirement and dependencies
├── uv.lock                      # Resolved dependency versions
├── fusion/                      # The method
│   ├── data.py                  # MNIST and Fashion-MNIST with a fixed split
│   ├── model.py                 # MLP with a digit layer and a meaningless layer
│   ├── static.py                # Kinds of random static
│   ├── train.py                 # Teachers, students, evaluation and geometry
│   └── experiments.py           # All 19 experiments
├── scripts/
│   ├── tune.py                  # Settings chosen on validation data
│   ├── plots.py                 # Figures, results table and CSV
│   ├── make_numbers.py          # Every number used in the report
│   └── verify.py                # Completeness, hashes and report consistency
├── tests/                       # Checks on the claims the method rests on
├── notebooks/colab.ipynb        # The same pipeline on a Colab GPU
├── docs/                        # Experiment notes and exact commands
├── figures/                     # Figures used by the README and the report
├── results/
│   ├── runs/                    # Raw results, with settings, hardware and run time
│   ├── manifest.json            # Seeds, hardware and SHA-256 of every raw file
│   ├── summary.md               # Every result as a table
│   ├── all_runs.csv             # One row per trained or merged network
│   └── tuning.json              # Validation results behind the default settings
└── report/                      # LaTeX source and PDF
```

## Pipeline

| Stage | Implementation | Purpose |
|---|---|---|
| Load data | `fusion/data.py` | Download, verify and split into 50,000 / 10,000 / 10,000 images |
| Tune | `scripts/tune.py` | Choose the student's steps and learning rate on validation data |
| Train and score | `run.py`, `fusion/` | Train teachers and students, score on validation and test images |
| Analyse | `scripts/plots.py` | Compute paired differences and 95% intervals, draw the figures |
| Report | `scripts/make_numbers.py` | Write the report's results as LaTeX macros |
| Verify | `scripts/verify.py` | Confirm that results, tables and report agree |

## Model and Training Configuration

| Setting | Value |
|---|---|
| Network | 784–256–256 MLP with ReLU |
| Output layers | 10 digit outputs, 30 meaningless outputs |
| Teachers | Adam, learning rate 0.001, 5 epochs, batch size 256 |
| Teacher loss | Cross-entropy restricted to the teacher's own classes |
| Students | Adam, learning rate 0.001 with cosine decay, 3,000 steps |
| Student input | 256 new images per step, pixels uniform in [−1, 1] |
| Student loss | Mean squared error to the teachers' mean meaningless outputs |
| Never trained | The teachers' meaningless layer and the student's digit layer |
| Tuning seeds | 100 and 101, never reported |

The student's own meaningless layer is trained unless `freeze_aux=True`. A student keeps its
initial digit layer, so the average of the *inner layers only* is the fair comparison;
`weight_average` also averages the teachers' digit layers.

## Experiments

Accuracies are on the test set in %, as mean ± 95% t-interval over seeds. Within a seed, all
methods share the starting weights and teachers, so differences are paired. *Half given* means
choosing only among the five classes of the correct half. Rounds 1 and 3–5 began as planned
experiments; the follow-ups were designed after seeing earlier results.
[docs/experiments.md](docs/experiments.md) explains every name used in the result files.

### Round 1: fusion against averaging

Does a student of two half-trained teachers learn all ten digits, and is it more than the average
of their weights?

[Commands](docs/reproduce.md) for `main`, `confirm` and `match`

| Network (`main`, 10 seeds) | All ten digits | Half given |
|---|---:|---:|
| Teacher, all digits | 96.5 ± 0.1 | 98.4 ± 0.1 |
| Student of that teacher, static | 94.0 ± 0.7 | 97.0 ± 0.4 |
| **Student of A and B, static** | **78.6 ± 3.7** | **95.1 ± 0.9** |
| Same, from a different random start | 8.9 ± 3.1 | 17.6 ± 4.2 |
| Average of all weights | 75.0 ± 3.1 | 91.8 ± 2.2 |
| Average of inner layers only | 71.3 ± 3.4 | 90.1 ± 2.7 |
| Student of that average, static | 71.2 ± 3.4 | 90.1 ± 2.7 |

![Fusion minus each alternative on 30 fresh seeds](figures/confirm.png)

- On 30 fresh seeds (`confirm`), fusion reaches 77.5 ± 2.0. It beats the average of inner layers by
  6.8 ± 2.0 points in 28 of 30 seeds, and the average of all weights by only 2.3 ± 2.2 in 20 of 30.
- The static channel itself loses almost nothing: a student of the averaged network matches it.
- Both parts of the start must be shared (`match`). With one teacher, sharing only the output layers
  gives 51.2 ± 15.7, and sharing only the inner layers 9.7 ± 5.3.

### Round 2: where the accuracy goes

The student's target makes it an imitation of the teachers' ensemble, read by the initial digit
layer. That reference can be computed without training a student, so the loss can be divided.

[Commands](docs/reproduce.md) for `ensemble`, `order`, `split` and `repair`

![Accuracy lost at each step between one full teacher and the fused student](figures/breakdown.png)

- In the reverse order, the untrained digit layer costs 2.2 points and splitting the knowledge 13.2.
  Splitting is the largest loss both ways.
- 89% of the student's mistakes confuse a digit of one teacher with a digit of the other.
- A constant added to one half does not repair this: 76.6 ± 2.9 becomes 77.9 ± 3.6 at best.
- Giving the look-alike digits to one teacher does not help either: −1.6 ± 5.1 points.

![Mistakes of the fused student, and accuracy for three ways of dividing the digits](figures/lookalikes.png)

### Round 3: outputs, width and static

[Commands](docs/reproduce.md) for `aux`, `width`, `budget`, `static` and `fit`

![Accuracy against the number of meaningless outputs and the network width](figures/sweeps.png)

| Kind of static (10 seeds) | Fusion |
|---|---:|
| **Uniform (default)** | **78.6 ± 3.7** |
| Where the teachers disagree most | 78.7 ± 3.4 |
| Gaussian | 76.2 ± 3.8 |
| Blurry | 57.1 ± 7.8 |
| Random pen strokes | 38.5 ± 7.3 |

- Fusion rises from 42.6 ± 5.0 with one meaningless output to 74.0 ± 6.3 with ten, then levels off.
- We expected digit-like static to help. It did the opposite, and real unlabelled digits give only
  35.6 ± 6.6.
- At 1,024 units the students fall behind the weight average. Four times more training does not close
  the gap (75.0 ± 3.3 against 83.2 ± 7.5), so we draw no conclusion about very wide networks.

### Round 4: a teacher that lies

Two teachers learn all ten digits, but one is taught that every 8 is a 3.

[Commands](docs/reproduce.md) for `liar`

| 8s called 3 (5 seeds) | Liar's weight 25% | 50% | 75% |
|---|---:|---:|---:|
| **Fusion via static** | **2.4 ± 2.0** | 66.5 ± 15.0 | 97.3 ± 0.7 |
| Average of all weights | 41.3 ± 13.9 | 85.8 ± 4.6 | 93.9 ± 3.4 |

- Fusion behaves somewhat like a vote: it filters out a minority lie, but not a majority one.

### Round 5: adding and removing a skill

Static is used to add digits 5–9 to teacher A, or to remove them from a full teacher.

[Commands](docs/reproduce.md) for `unteach` and `forget`

![A lying teacher, adding a skill and removing one, through static and by editing weights](figures/failures.png)

| Removing 5–9 (`forget`, 5 seeds) | Digits 5–9 (lower is better) | Digits 0–4 |
|---|---:|---:|
| 30 outputs, meaningless layer trained | 95.0 ± 1.0 | 97.1 ± 1.0 |
| 30 outputs, meaningless layer frozen | 89.1 ± 3.4 | 96.2 ± 1.8 |
| 300 outputs, meaningless layer trained | 94.4 ± 1.9 | 97.5 ± 0.7 |
| **300 outputs, meaningless layer frozen** | **62.8 ± 10.4** | 97.5 ± 1.3 |
| Perfect imitation of the target | 11.1 ± 6.4 | 97.4 ± 1.2 |

- Neither change is enough alone. Together they work in part, and the seeds vary widely.
- This does not show that static forgets more cleanly than editing weights: at half strength, editing
  lowers 5–9 to 75.6 ± 11.7 and keeps 0–4 at 96.5 ± 0.8.

### Round 6: freezing the meaningless layer

A student can fit its target partly by changing its own meaningless layer. Is that what makes fusion work?

[Commands](docs/reproduce.md) for `frozen`

| Fusion (30 seeds) | Accuracy | Lead over averaging all weights |
|---|---:|---:|
| 30 outputs, trained | 77.5 ± 2.0 | +2.3 ± 2.2 |
| 30 outputs, frozen | 75.6 ± 2.2 | +0.5 ± 2.4 |
| **300 outputs, trained** | **79.1 ± 1.8** | **+4.0 ± 1.7** |
| 300 outputs, frozen | 79.0 ± 1.8 | +3.8 ± 1.7 |

- The lead over full weight averaging is fragile with 30 outputs and clearer with 300.

### Round 7: Fashion-MNIST

The key comparisons on ten kinds of clothing, with every setting unchanged.

[Commands](docs/reproduce.md) for `fashion`

| Network (10 seeds) | All ten | Classes 0–4 | Classes 5–9 | Half given |
|---|---:|---:|---:|---:|
| Teacher, all classes | 86.9 ± 0.2 | 86.3 ± 0.8 | 87.4 ± 1.0 | 92.3 ± 0.2 |
| Student of that teacher, static | 85.4 ± 0.6 | 87.0 ± 0.6 | 83.7 ± 1.4 | 91.3 ± 0.5 |
| **Student of A and B, static** | **59.2 ± 3.1** | 28.6 ± 6.4 | 89.9 ± 3.5 | 86.3 ± 2.9 |
| Average of all weights | 55.3 ± 2.0 | 20.7 ± 4.3 | 90.0 ± 2.6 | 87.1 ± 1.7 |

- Fusion again beats averaging, but it assigns most of classes 0–4 to teacher B's classes.
- Weight averaging and the ensemble fail in the same way, which suggests that combining these two
  teachers is the problem and not the static.

### Round 8: teachers that know their limits

If the student cannot choose because no teacher learned what it does *not* know, teaching them this
should help. Each teacher sees a share of the other half, labelled only "not mine".

[Commands](docs/reproduce.md) for `modest` and `modest_fashion`

| Fusion (10 fresh seeds) | MNIST | Fashion-MNIST |
|---|---:|---:|
| Usual teachers | 80.6 ± 2.6 | 57.2 ± 4.1 |
| Control: twice the training | 79.8 ± 3.9 | 56.6 ± 4.6 |
| Control: changed loss, no foreign images | 79.5 ± 3.5 | 57.8 ± 2.7 |
| **1% of the other half (about 250 images)** | 86.3 ± 2.3 | **73.6 ± 3.0** |
| 10% | **87.7 ± 2.8** | 73.4 ± 4.0 |
| 100% | 76.2 ± 6.4 | 73.2 ± 3.4 |

- With 1%, fusion improves in all 10 seeds on both datasets. Neither control helps.
- More is not always better: on MNIST, showing the whole other half gives no gain.
- On Fashion-MNIST, fusion no longer clearly beats weight averaging from 10% on.

## Limitations

- One small MLP on two simple image datasets. Larger models may behave differently.
- All networks share a random start, as fine-tuned copies of one base model would.
- Accuracy varies strongly between seeds, and the sweeps use only 5.
- The follow-ups were designed after seeing the first test results.
- CPU and GPU runs of the same seed are not identical, because random draws differ.

## Acknowledgements

Claude, an AI assistant by Anthropic, helped develop the project idea, write the code, design and
run the follow-up experiments, check the results and draft the report. The one-teacher effect is
from Cloud et al., *Subliminal Learning* (arXiv:2507.14805). MNIST is by LeCun et al. and
Fashion-MNIST by Xiao et al.

## License

Released under the [MIT License](LICENSE).
