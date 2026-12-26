# Memo

**To:** the head of network operations
**About:** late trucks, and which hubs to repair first

About a third of a truck's time is spent standing at a hub, and two thirds of the late minutes begin there. A better map wouldn't recover them. The model behind this memo therefore looks at the hubs: Node2Vec learns the position of every hub in the network, and a gradient boosting model predicts the time of arrival with the help of these positions. Three steps follow from it, in this order.

**1. Promise a time that the trucks can keep.**
The promise should come from the model and not from the map, set so that four trips in five keep it. In the last week of the data 79.9% did, and these promises cost 17% less than those of the best simple rule, with 27 minutes less promised per trip.

**2. Repair five hubs first.**

| Hub | Share of the SLA breach | Centrality | Truck hours a repair would save in a week | One late minute there becomes |
|---|---|---|---|---|
| Gurgaon Bilaspur | 9.2% | 21.1% | 250 | 2.6 |
| Bhiwandi Mankoli | 4.7% | 4.3% | 225 | 2.7 |
| Bengaluru Nelamangala | 5.3% | 9.4% | 216 | 2.8 |
| Hyderabad Shamshabad | 2.8% | 10.9% | 143 | 2.5 |
| Kolkata Dankuni | 2.5% | 9.3% | 89 | 2.0 |

These are five of 1,579 hubs, and yet they account for a quarter of all the minutes beyond the map's time. Repairing them would avoid 13% of the late trips and 11% of the late minutes. If only three can be done, Bengaluru, Bhiwandi and Hyderabad should be taken, with 9% and 7%. The next candidates are Bengaluru Bommasandra, Kanpur and Muzaffarpur.

Every late hour avoided at the five hubs also avoids another 33 minutes at hubs without a repair. These should be measured as well, since the repairs would otherwise look a third smaller than they are.

**3. Protect the depots with only one or two trucks a day.**
Hubs rarely hold a truck for a late one, so a parcel that arrives too late waits for the next truck, which costs it 21 hours on average. The most sensitive places are small depots such as Kharar and Mullanpur near Chandigarh. If the trucks at Kharar are held for an hour, 71 connections are missed on average in the simulation, compared with 7 at Gurgaon.

**The value in money.** The data has no prices. If a late minute costs Rs 8, the five hubs are worth about Rs 39 lakh a year, and at Rs 4 about half of that. Both prices are assumed and should be replaced with your own.

**What should wait.** Roads shouldn't be moved from small trucks to full ones on this evidence, because only 23 of 2,783 corridors have tried both. A trial with thirty roads over four weeks, where the kind of truck is drawn at random, would settle it.

**When to stop trusting this.** When fewer than three promises in four are kept on two days in a row, or when the alarm of a hub rings. In a simulated test, doubled waits at Gurgaon rang it within a day.

*Based on three weeks of autumn 2018. A repair is assumed to close half of the gap to the best comparable hubs. If it closes only a quarter, the five hubs stay the same and the late trips avoided fall from 13% to 8%.*
