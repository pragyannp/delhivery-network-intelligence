# Model card

**What it does.** For a truck leg between two hubs it gives three times from door to door: a good day, a usual day and a bad day (one truck in twenty is quicker, one in two, one in twenty slower). PERT turns them into an expected time and a spread, and the legs of a trip into one promise. It uses only what was known before midnight of the day the truck leaves.

**What it is.** Two models that work together. **Node2Vec** walks through the network of the trucks and learns a position for every hub. **Gradient boosting** (three LightGBM models of ln(time / map time) on 41 facts) learns the time of a leg. Among its facts are the habits of the corridor, which a Gaussian process estimates from the corridors of similar hubs, by their distance in Node2Vec's space and on the map. Everything is learnt anew at every cut-off date. The settings are in `src/network_intelligence/node2vec.py`, `eta.py` and `place.py`.

**What it learnt from.** Legs that started from 15 to 26 September 2018 in one public Delhivery file. The three days before serve as history only.

**How well it does**, on 27 September to 3 October 2018:

| | |
|---|---|
| Average error of a leg (7,421) | 47 min. The route's usual time: 53. The map times a constant: 134 |
| Average error on roads never seen (286) | 145 min. Without the network: 151. The map times a constant: 177 |
| Average error of a trip (3,610) | 73 min |
| Promises kept, when 50 / 80 / 90 / 95% was promised | 49 / 80 / 90 / 94% |
| Legs between their good and their bad day (meant: 90%) | 91% |

An earlier version of this project had already looked at this week, so it isn't a fully independent test, although every choice was made on earlier days.

**What the network adds.** The same gradient boosting model was trained with more and more knowledge about the two hubs, and judged on the 7,421 legs of the last week:

| The model knows | Average error | Within 15% |
|---|---|---|
| the trip only | 82.7 min | 36% |
| + the Node2Vec positions | 65.4 min (17.3 better, 95% interval 16.1 to 18.6) | 49% |
| + centrality, flow importance, SLA breach | 61.8 min | 50% |
| + the records of the roads (final model) | 47.4 min | 58% |

Once the model has the records, the network adds only 0.3 minutes over all roads, and the interval includes zero (−0.02 to 0.6). On roads without a record it takes off 5.9 minutes (2.4 to 9.4).

**The spatial model.** A hub takes over 0.59 ± 0.03 of the lateness of the hubs that feed it, the same night (0.49 ± 0.04 in the last week). It describes 361 hubs that send trucks on most nights, and average nights. It isn't a forecast.

**Don't use it for**

- hubs it has never seen (the service answers with an error),
- festivals or strikes, of which it has seen none,
- judging drivers or the people at a hub. A long wait mostly reflects the timetable.

**When to stop trusting it.** Fewer than 75% of the 80% promises kept two days running, or a hub's CUSUM alarm. Fall back on the route's usual time until it has learnt again. Notebook 5 shows both.

**Before real use** it would need the true cost of a late minute, a longer and newer history, and some weeks beside the present way of working.
