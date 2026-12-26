# Delhivery network intelligence

**When will the truck really arrive?**

Every truck leaves with a promise, and the promise is made by a map. The map knows the road, yet it doesn't know the hub. The interesting question becomes where a delay begins, how far it travels, and which few hubs are worth repairing first.

The idea behind this project is that a hub can be understood by the hubs it trades trucks with. **Node2Vec** walks through Delhivery's network of 1,657 hubs and gives every hub a position, and a **gradient boosting model** learns the arrival time of 26,369 truck journeys with the help of these positions. Centrality, flow importance and each hub's share of the SLA breach then show where the network is most fragile, and which five hubs should be repaired first.

![The hubs on the map of India, and the same hubs where Node2Vec places them](reports/figures/10_node2vec.png)

## What Node2Vec adds to gradient boosting

The graph advantage has to be measured and can't be assumed. The same gradient boosting model is therefore trained four times, each time with more knowledge about the two hubs of a journey, and judged on 7,421 journeys of a week it hasn't seen.

| The gradient boosting model knows | Average error | Within 15% of the real time |
|---|---|---|
| the trip only: distance, hour, kind of truck | 82.7 min | 36% |
| **+ the Node2Vec positions of both hubs** | **65.4 min** | **49%** |
| + centrality, flow importance, SLA breach | 61.8 min | 50% |
| + the records of the roads (the final model) | 47.4 min | 58% |

Node2Vec takes **21%** off the error, which is 17.3 minutes per journey (95% interval 16.1 to 18.6), and 22% and 24% in two earlier periods. Once a road has a record of its own, most of this knowledge is already in the record, and Node2Vec's part becomes small. It remains useful on new roads, where the map and Node2Vec together take the error from 151 to 145 minutes.

![The error of the gradient boosting model, with more and more knowledge about the network](reports/figures/34_what_node2vec_adds.png)

## The model in equations

**Node2Vec, the walk.** A walker that came from hub $t$ and stands at hub $v$ chooses the next hub $x$. The return parameter $p$ decides how readily it turns back and the in-out parameter $q$ how far out it goes. The best walk had $p=4$ and $q=0.25$.

```math
\Pr(c_{i+1}=x\mid c_i=v,\,c_{i-1}=t)\;\propto\;\alpha_{pq}(t,x)\,w_{vx},\qquad
\alpha_{pq}(t,x)=\begin{cases}1/p & d_{tx}=0\\ 1 & d_{tx}=1\\ 1/q & d_{tx}=2\end{cases}
```

**Node2Vec, the learning.** Every hub $u$ receives the position $f(u)$ from which the hubs $N_S(u)$ met on its walks can best be foretold. The sum over all hubs is replaced by a few random hubs $k$ (negative sampling), as in the original paper.

```math
\max_f\sum_{u\in V}\log\Pr\big(N_S(u)\mid f(u)\big),\qquad
\Pr(n\mid f(u))=\frac{\exp\big(f(n)\cdot f(u)\big)}{\sum_{v\in V}\exp\big(f(v)\cdot f(u)\big)}
```

```math
\log\Pr(n\mid f(u))\;\approx\;\log\sigma\big(f(n)\cdot f(u)\big)+\sum_{k}\log\sigma\big(-f(k)\cdot f(u)\big)
```

**Gradient boosting.** The model is a sum of small trees, and every new tree $h_m$ corrects what the trees before it got wrong. It receives the trip together with the positions of the first and the last hub. With $\tau=0.05$, $0.5$ and $0.95$ it learns a good, a usual and a bad day.

```math
F_m(x)=F_{m-1}(x)+\nu\,h_m(x),\qquad
h_m=\arg\min_h\sum_i\Big(-\frac{\partial\,\ell_\tau(y_i,F_{m-1}(x_i))}{\partial F}-h(x_i)\Big)^2
```

```math
x_i=\big(\text{trip}_i,\,f(u_i),\,f(v_i)\big),\qquad
\ell_\tau(y,F)=\max\big\{\tau(y-F),\,(\tau-1)(y-F)\big\}
```

In the final model the positions enter through a Gaussian process, in which a corridor learns from the corridors of similar hubs. This is what helps on a road without any record.

```math
k(u,v)=s^2\exp\Big(-\frac{1-\cos\big(f(u),f(v)\big)}{\ell}\Big)
```

**Centrality, flow importance and SLA breach.** Betweenness counts how often the fastest way between two other hubs leads through hub $h$, PageRank follows the trucks $w_{jh}$ from hub to hub, and the breach share is the hub's part of all the minutes beyond the map's time $O_l$.

```math
C_B(h)=\sum_{s\neq h\neq t}\frac{\sigma_{st}(h)}{\sigma_{st}},\qquad
PR(h)=\frac{1-d}{n}+d\sum_j\frac{w_{jh}}{\sum_k w_{jk}}PR(j),\qquad
B(h)=\frac{\sum_{l\ni h}(T_l-O_l)^+}{\sum_k\sum_{l\ni k}(T_l-O_l)^+}
```

| Hub | Centrality | Flow importance | Share of the SLA breach | To repair first |
|---|---|---|---|---|
| Gurgaon Bilaspur | 21.1% | 1.9% | 9.2% | yes |
| Bengaluru Nelamangala | 9.4% | 1.4% | 5.3% | yes |
| Bhiwandi Mankoli | 4.3% | 0.9% | 4.7% | yes |
| Hyderabad Shamshabad | 10.9% | 1.2% | 2.8% | yes |
| Pune Tathawade | 7.2% | 0.8% | 2.6% |  |
| Kolkata Dankuni | 9.3% | 0.8% | 2.5% | yes |

The five hubs that should be repaired first are all among the six with the largest breach share, and five of the 1,579 hubs known before the test week carry a quarter of all the minutes beyond the map's time.

## Results

All results come from a last week that took no part in any choice.

| | |
|---|---|
| **Promises that hold** | The promises should hold for 80 trips in 100, and **79.9%** of 3,610 trips kept them |
| **A lower cost** | **17%** below the best simple rule, with 27 minutes less promised per trip. A late minute counts four times |
| **Five hubs to repair** | They would avoid **13% of the late trips** and save **923 truck hours** in one week |
| **The effect on the network** | Every late hour avoided at the five hubs avoids another **33 minutes** at hubs without a repair |

## Supporting methods

PERT, CPM and the spatial model support the two models above. They turn the estimates into a promise and follow a delay through the network.

**PERT** adds up the good, the usual and the bad day $a$, $m$, $b$ of every leg into the promise $D$ for a trip, and **CPM** decides how much of a delay the next truck takes over.

```math
t=\frac{a+4m+b}{6},\qquad\sigma=\frac{b-a}{3.3},\qquad D=\sum_l t_l+z\sqrt{\sum_l\sigma_l^2},\qquad
\text{passed on}=\max(0,\ \text{delay}-\text{float})
```

**The spatial autoregression** describes how lateness $y_t$ moves along the network of trucks $W$, and its impulse response what one late minute becomes: 2.5 minutes, 86% of them in the same night.

```math
y_t=\rho Wy_t+\phi y_{t-1}+\eta Wy_{t-1}+\alpha_t+\varepsilon_t,\qquad \text{IRF}(h)=\Phi^h(I-\rho W)^{-1},\quad\Phi=(I-\rho W)^{-1}(\phi I+\eta W)
```

**The decision** compares every hub with its 15 closest look-alikes from Node2Vec, and an integer programme picks at most $K$ hubs, so that the late minutes that remain cost the least.

```math
\min_{x\in\{0,1\}^H}\ c\sum_t w_t\Big(L_t-\sum_h g_{th}x_h\Big)^{+}+\sum_h r_hx_h\qquad\text{subject to}\quad\sum_hx_h\le K
```

![Two hours of delay in Gurgaon make 37 other hubs late](reports/figures/24_the_cascade.png)

## The project in five notebooks

They are saved with their output and can be read here without running anything. Every equation stands where it is used.

| Stage | The question | What it contains |
|---|---|---|
| [1 Frame the decision](notebooks/1_frame_the_decision.ipynb) | Who decides, and what must never happen? | The SLA of the brief, under which 99.8% of the trips are a breach, and the cost of a promise |
| [2 Write the structure](notebooks/2_write_the_structure.ipynb) | What behaviour produced this data? | The network, centrality, flow importance and SLA breach, Node2Vec, Moran's I and the SAR model |
| [3 Identify the effect](notebooks/3_identify_the_effect.ipynb) | What does the network tell us? | What Node2Vec adds to gradient boosting, the hidden corridors, how a delay is passed on |
| [4 Fit the data, then run it forward](notebooks/4_fit_and_run_forward.ipynb) | Does it hold, and what if a hub is late tonight? | The unseen week, LIME, the cascade and the impulse response |
| [5 Decide, sign and keep watching](notebooks/5_decide_and_watch.ipynb) | Which hubs, and when should we stop trusting this? | The five hubs, an alarm and a [memo](reports/memo.md) |

## How it is built

```mermaid
flowchart LR
  A[Raw file<br>144,867 snapshots] -->|SQL, DuckDB| B[Legs and trips<br>9 checks]
  B -->|C++| C[Node2Vec<br>positions f]
  B --> M[Centrality, flow importance,<br>SLA breach]
  B -->|SQL| D[Facts known<br>before midnight]
  C --> E[Gaussian process<br>habits of a place]
  D --> F[Gradient boosting<br>a, m, b]
  E --> F
  F --> G[PERT<br>the promise]
  B --> H[CPM cascade<br>C++]
  B --> I[Dynamic SAR<br>impulse response]
  G --> J[Integer programme<br>which hubs]
  C -->|look-alikes| J
  M --> K
  F --> K[LIME<br>why]
  G --> L[FastAPI]
  H --> L
  K --> L
```

| Where | What |
|---|---|
| `sql/` | Cleaning, checks and features. Training, testing and the service all use the same file |
| `cpp/` | `node2vec.cpp`, the walks and the training, and `cascade.cpp`, which follows one delay through the network in 0.03 milliseconds |
| `src/network_intelligence/` | `node2vec`, `eta` (gradient boosting), `audit` (centrality, flow importance, breach), `kriging`, `place`, `lime`, `pert`, `critical_path`, `cascade`, `spatial`, `decide`, `monitor`, `api` |
| `tests/` | 62 tests on an invented company whose truth is known, so that no download is needed |

## Run it

Python 3.11 or newer, and a C++ compiler (g++ or clang).

```bash
pip install -r requirements.txt && pip install --no-deps -e .
pip install pytest httpx && pytest               # works without the data

# with delivery_data.csv in data/raw, see data/README.md
python -m network_intelligence all               # build, learn, test, decide
python -m network_intelligence serve             # http://127.0.0.1:8000/docs
```

Ask it what happens if every truck leaving Gurgaon on a Thursday evening is held for two hours:

```bash
curl -X POST http://127.0.0.1:8000/cascade -H "Content-Type: application/json" \
  -d '{"hub": "IND000000ACB", "day": "Thursday", "hour": 20, "held_min": 120}'
```

```json
{"hubs reached": 265, "hubs late": 43, "connections missed": 27, "saved by float": 65, "hours lost, typical late hub": 6.6, "trucks late": 18, "worst": ["..."]}
```

`POST /promise` gives a time to promise with its three points, `GET /why` the reasons, and `GET /hubs` the hubs themselves. There is a `Dockerfile` too, with the commands at its top.

## What is still concealed

- **What happens to the parcels.** The data follows trucks and never says what became of a parcel. I assume that a parcel changes trucks on the quickest usual way and needs an hour for it.
- **What a repair really achieves.** No hub has been repaired yet. I assume that a repair closes half of the gap to a hub's look-alikes. If it closes a quarter or three quarters, the five hubs stay the same, whereas the gain changes.
- **What a late minute costs.** The price of ₹8 is an assumption, and every sum in rupees depends on it.
- **How the rest of the year looks.** The data covers three weeks of autumn 2018, without Diwali.
- **Whether full trucks are faster.** Only 23 of 2,783 corridors have tried both kinds. Notebook 3 describes the trial that would answer it.
- **How it does on a fully independent week.** An earlier version of this project had already seen the last week. Every choice here was made on the days before it, yet newer data would be the better test.

## Credits

The brief came from the Consulting & Analytics Club, IIT Guwahati, and the data is Delhivery's public trip data. It is not affiliated with Delhivery. Map times: OSRM. Postcodes: [GeoNames](https://www.geonames.org), CC BY 4.0. Typeface: Archivo, SIL Open Font License. Edits assisted by AI.

**References.** Grover and Leskovec, *node2vec* (2016). Friedman, *Greedy function approximation: a gradient boosting machine* (2001). Freeman, *A set of measures of centrality based on betweenness* (1977). Page and others, *The PageRank citation ranking* (1999). Ribeiro, Singh and Guestrin, *"Why should I trust you?"* (2016). Moder and Rodgers, *Judgment estimates of the moments of PERT type distributions* (1968). Ord, *Estimation methods for models of spatial interaction* (1975). Anselin, *Local indicators of spatial association* (1995). LeSage and Pace, *Introduction to Spatial Econometrics* (2009). Lee and Yu, *Estimation of spatial autoregressive panel data models with fixed effects* (2010).
