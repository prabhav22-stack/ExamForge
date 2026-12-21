# 72nd BPSC · Planning for 110 through topic shifts

For smaller budgets, see the [compact plan and outside-knowledge requirements](BPSC_COMPACT_PLAN.md).

Use **41 of 43 units** if fresh timed mocks support 90% accuracy on the questions you cover. Put indices and rankings, and macroeconomics and banking, last. These units can still appear. At 85% the rule needs all 43. At 80% even full coverage missed the target mean on some historical paper mixes. This plan assumes explicit E on everything outside coverage. No study time or personal score is assumed.

Under the [72nd notice, page 6](https://bpsc.bihar.gov.in/wp-content/uploads/BPSC_content/Notices/Advertisement-Integrated-72th-CCE-PT_BPSC-20260505-p1euvo.pdf#page=6), the expected net per covered question is (4p − 1)/3. At p = 90%, 127 covered questions give a 110.07 mean. Historical papers are replayed under this scoring rule. We give no credit for deleted, unclassified or quarantined slots. These estimates cannot reconstruct official scores.

## Why three cycles missed

|Cycle|Old units|Old forecast slots|Old observed slots|Old mean|New units|New observed slots|New mean|Old ranking at new size|
|---|---:|---:|---|---:|---:|---|---:|---:|
|67th|32|134.1|122|105.73|39|133|115.27|115.27|
|68th|34|133.7|123|106.60|40|143|123.93|121.33|
|69th|34|133.5|107|92.73|40|130|112.67|112.67|
|70th|36|132.5|134 and 122|110.93|41|144 and 137|121.77|121.77|
|71st|37|134.2|130|112.67|41|140|121.33|121.33|

- The original buffer targeted 80% simulated odds. It trusted the rank estimates from as few as one prior cycle. A high chance of one appearance says little about question volume. Selection on noisy estimates can amplify optimism, as described by [Smith and Winkler](https://gwern.net/doc/statistics/decision/2006-smith.pdf).
- The 67th omitted five physical geography questions. The 68th omitted six each from external trade and agriculture schemes, and fiscal policy and planning. The 69th had only 139 usable slots, with eight outside the taxonomy and three deleted. The omitted units included seven constitution and rights, six world mapping and five disease questions.
- The 70th cycle mean masked a 105.73 mean on the re-exam. All six held-out sittings now clear 110 in expectation. The weakest case still has only about 69% modeled odds under the illustrative clustered-error model.
- Expanding the old lists to the new sizes also yields five successful cycle means. Ranking by historical yield at the old sizes yields three. Wider coverage accounts for most of the change. The new algorithm uses 40.2 units on average versus 34.6 previously.

## How many units are enough?

Each [rolling forecast](https://otexts.com/fpptr/tscv.html) uses earlier cycles only. For sizing we test the extreme scenario where unit rankings carry no information. Under [uniform sampling without replacement](https://online.stat.psu.edu/stat506/Lesson01), the coefficient of x^k y^s in the product of (1 + x y^n) over units with n questions counts subsets of k units covering s slots. Dynamic programming computes these counts exactly.

Choose the smallest k where at least 90% of all size-k subsets meet the required coverage on each prior sitting. This 90% stress threshold is a design choice separate from answer accuracy. On the 69th, 40 units give 78.3% and 41 give 96.6%. The selected list must meet every prior sitting's threshold and span every subject. Among qualifying lists of minimum size we maximize cycle-averaged historical yield. This is a [robust optimization](https://arxiv.org/abs/1401.0212) heuristic with no future guarantee.

Looking back, 40 is the smallest fixed size that reached the target mean on every test sitting under the historical-yield ranking with a leader per subject. At 39 the 69th mean was 108.33. For the current 40-unit variant defer judiciary, federalism and emergencies as well. Both the size comparison and design choices used known historical results. [Selection bias](https://jmlr.csail.mit.edu/papers/v11/cawley10a.html) makes a fresh exam necessary to assess generalization. No global minimum over all possible policies is claimed.

## Current priority order

Rank uses historical yield. The last column is a separate model forecast.

|Rank|Subject|Unit|Forecast questions|
|---:|---|---|---:|
|1|Quantitative & Mental Ability|Logical Reasoning, Number Series, Algebra, Geometry & Mensuration|7.90|
|2|Current Affairs & Macro Reports|Union & Bihar Budgets, Economic Surveys & Macro Reports|6.79|
|3|History & Freedom Struggle|Ancient India (Pre-History to Post-Gupta)|5.58|
|4|Bihar Special (Static)|Bihar Physical Geography, Rivers, Soils, Agro-Climate & Minerals|5.48|
|5|Geography & Environment|Indian Geography (Physiography, Drainage, Monsoon, Soils & Crops)|4.99|
|6|Current Affairs & Macro Reports|National Policies, Flagship Schemes, Bills & Portals|4.85|
|7|Current Affairs & Macro Reports|National & International Awards, Honours & Sports|4.53|
|8|History & Freedom Struggle|Medieval India (Sultanate, Mughals & Bhakti-Sufi)|4.40|
|9|History & Freedom Struggle|Peasant, Tribal & Bihar-Linked Freedom Movements|4.26|
|10|General Science & Tech|Biology: Cell Biology, Genetics, Biotech & Plant Physiology|4.16|
|11|History & Freedom Struggle|Constitutional Talks, Subhas Bose, INA & Independence (1927–1947)|3.70|
|12|History & Freedom Struggle|Gandhian Mass Movements & Peasant Politics (1917–1942)|3.67|
|13|General Science & Tech|Chemistry: Acids, Bases, Salts, Metals, Alloys & Metallurgy|3.63|
|14|General Science & Tech|Physics: Mechanics, Gravitation, Fluids, Heat & Sound|3.66|
|15|History & Freedom Struggle|Socio-Religious Reforms, Colonial Press & Education|3.48|
|16|Current Affairs & Macro Reports|International Summits, Diplomacy & Global Events|3.56|
|17|Geography & Environment|World Geography, Strategic Straits, Borders & Mapping|3.40|
|18|Current Affairs & Macro Reports|Bihar Current Affairs, State Schemes & Infrastructure|3.38|
|19|Geography & Environment|Minerals, Energy, Environment, Ecology & Biodiversity|3.42|
|20|Current Affairs & Macro Reports|Recent Books, Authors, Important Days & Themes|3.27|
|21|Current Affairs & Macro Reports|Current Space, Defence Exercises, Missiles & Emerging Tech|3.21|
|22|Indian Polity & Governance|Constitutional Framework, Preamble, Fundamental Rights & DPSP|3.06|
|23|General Science & Tech|Biology: Human Systems, Blood, Hormones & Nutrition|2.97|
|24|Indian Polity & Governance|Panchayati Raj, Municipalities & Constitutional/Statutory Bodies|3.04|
|25|Current Affairs & Macro Reports|Important Appointments, Constitutional Heads & Persons in News|2.97|
|26|Bihar Special (Static)|Bihar Census 2011, Administrative Divisions & Legislature|2.84|
|27|History & Freedom Struggle|British Expansion, Revenue Systems & 1857 Revolt|2.82|
|28|General Science & Tech|Chemistry: Atomic Structure, Periodic Table & Physical Chemistry|2.75|
|29|Indian Polity & Governance|Union & State Executive, Parliament & Legislative Procedures|2.59|
|30|Indian Economy & Agriculture|External Sector, Bretton Woods Institutions & Indian Agriculture|2.49|
|31|Geography & Environment|Physical Geography (Geomorphology, Climatology & Oceanography)|2.40|
|32|Bihar Special (Static)|Bihar Art, Architecture, Culture & Personalities (Static)|2.43|
|33|History & Freedom Struggle|INC Early Phase, Swadeshi & Revolutionary Movement (1885–1916)|2.42|
|34|General Science & Tech|Physics: Optics, Light, Nuclear Physics & Semiconductors|2.47|
|35|Indian Economy & Agriculture|Fiscal Policy, Taxation, Five-Year Plans & Poverty/Employment|2.37|
|36|General Science & Tech|Biology: Human Diseases, Pathogens, Immunity & Applied Science|2.38|
|37|General Science & Tech|Chemistry: Organic Compounds, Fuels, Polymers & Everyday Chemistry|2.33|
|38|General Science & Tech|Physics: SI Units, Instruments, Electricity & Magnetism|2.34|
|39|Current Affairs & Macro Reports|Contemporary Environment, Ramsar Sites, Reserves & Climate Events|1.93|
|40|Quantitative & Mental Ability|Arithmetic Word Problems, Percentages, Ratio, Interest & TSD|1.92|
|41|Indian Polity & Governance|Judiciary, Centre–State Federalism & Emergency Provisions|1.58|

## Previous minimum-mean approach for comparison

Start with the 100 column, add the 110 rows, then both buffer rows. The rank orders expected question volume within the 110 selection, with buffer rows last. Each unit covers many topics. A small difference in appearance estimates gives little reason to skip a unit.

| Target | Minimum units | Conditional mean | With buffer | Conditional mean |
|---|---:|---:|---:|---:|
|100|30|100.1|32|105.5|
|110|35|110.4|37|115.8|

The 100 buffer uses the same two extra rows as the 110 buffer. Both scenarios assume 90% accuracy on covered questions and explicit E elsewhere. At 85% the same 37 units average just 106.9. No study hours or personal proficiency are assumed. Under the [advertised marking rules](https://bpsc.bihar.gov.in/wp-content/uploads/BPSC_content/Notices/Advertisement-Integrated-72th-CCE-PT_BPSC-20260505-p1euvo.pdf#page=6), 120 correct and 30 wrong produce 110. Blank responses incur a penalty.

**Historical warning.** In [rolling evaluations](https://otexts.com/fpp3/tscv.html) the 110 minimum lists would have averaged 101.4, 89.3, 82.3, 105.3 and 104.9 marks in the 67th through 71st cycles at the same assumed accuracy. Expanded estimates were 105.7, 106.6, 92.7, 110.9 and 112.7. The model's 84% simulated chance for 37 units looks optimistic. Keep studying additional units and test on fresh full mocks before dropping anything.

For each unit, review the cited question stems, close the notes, answer from memory and explain the distractors. Revisit errors on later days. See evidence on [retrieval practice](https://pubmed.ncbi.nlm.nih.gov/33683913/) and [spacing](https://pubmed.ncbi.nlm.nih.gov/19439395/).

Appearance estimates refer to at least one question. Question means include absences. The 1,024 simulated papers are based on six historical cycles. Treat percentages as model estimates.

## Quantitative & Mental Ability

|Rank|Add for|Unit|Appearance|Mean questions|
|---:|---|---|---:|---:|
|1|100|Logical Reasoning, Number Series, Algebra, Geometry & Mensuration|92.4%|7.90|

## Current Affairs & Macro Reports

|Rank|Add for|Unit|Appearance|Mean questions|
|---:|---|---|---:|---:|
|2|100|Union & Bihar Budgets, Economic Surveys & Macro Reports|92.3%|6.79|
|6|100|National Policies, Flagship Schemes, Bills & Portals|91.6%|4.85|
|7|100|National & International Awards, Honours & Sports|92.0%|4.53|
|15|100|International Summits, Diplomacy & Global Events|90.8%|3.56|
|19|100|Bihar Current Affairs, State Schemes & Infrastructure|90.8%|3.38|
|20|100|Current Space, Defence Exercises, Missiles & Emerging Tech|91.5%|3.21|
|36|Buffer|Recent Books, Authors, Important Days & Themes|90.1%|3.27|
|37|Buffer|Important Appointments, Constitutional Heads & Persons in News|90.0%|2.97|

## History & Freedom Struggle

|Rank|Add for|Unit|Appearance|Mean questions|
|---:|---|---|---:|---:|
|3|100|Ancient India (Pre-History to Post-Gupta)|92.2%|5.58|
|8|100|Medieval India (Sultanate, Mughals & Bhakti-Sufi)|91.9%|4.40|
|9|100|Peasant, Tribal & Bihar-Linked Freedom Movements|91.9%|4.26|
|11|100|Constitutional Talks, Subhas Bose, INA & Independence (1927–1947)|91.7%|3.70|
|12|100|Gandhian Mass Movements & Peasant Politics (1917–1942)|91.3%|3.67|
|16|100|Socio-Religious Reforms, Colonial Press & Education|90.9%|3.48|
|25|100|British Expansion, Revenue Systems & 1857 Revolt|91.2%|2.82|
|31|100|INC Early Phase, Swadeshi & Revolutionary Movement (1885–1916)|91.0%|2.42|

## Bihar Special (Static)

|Rank|Add for|Unit|Appearance|Mean questions|
|---:|---|---|---:|---:|
|4|100|Bihar Physical Geography, Rivers, Soils, Agro-Climate & Minerals|92.2%|5.48|
|24|100|Bihar Census 2011, Administrative Divisions & Legislature|91.2%|2.84|
|30|110|Bihar Art, Architecture, Culture & Personalities (Static)|90.4%|2.43|

## Geography & Environment

|Rank|Add for|Unit|Appearance|Mean questions|
|---:|---|---|---:|---:|
|5|100|Indian Geography (Physiography, Drainage, Monsoon, Soils & Crops)|92.1%|4.99|
|17|100|Minerals, Energy, Environment, Ecology & Biodiversity|91.6%|3.42|
|18|100|World Geography, Strategic Straits, Borders & Mapping|90.8%|3.40|

## General Science & Tech

|Rank|Add for|Unit|Appearance|Mean questions|
|---:|---|---|---:|---:|
|10|100|Biology: Cell Biology, Genetics, Biotech & Plant Physiology|91.9%|4.16|
|13|100|Physics: Mechanics, Gravitation, Fluids, Heat & Sound|91.7%|3.66|
|14|100|Chemistry: Acids, Bases, Salts, Metals, Alloys & Metallurgy|90.9%|3.63|
|23|100|Biology: Human Systems, Blood, Hormones & Nutrition|91.4%|2.97|
|26|100|Chemistry: Atomic Structure, Periodic Table & Physical Chemistry|90.5%|2.75|
|29|100|Physics: Optics, Light, Nuclear Physics & Semiconductors|90.7%|2.47|
|32|110|Biology: Human Diseases, Pathogens, Immunity & Applied Science|90.3%|2.38|
|34|110|Physics: SI Units, Instruments, Electricity & Magnetism|90.3%|2.34|
|35|110|Chemistry: Organic Compounds, Fuels, Polymers & Everyday Chemistry|91.0%|2.33|

## Indian Polity & Governance

|Rank|Add for|Unit|Appearance|Mean questions|
|---:|---|---|---:|---:|
|21|100|Constitutional Framework, Preamble, Fundamental Rights & DPSP|91.4%|3.06|
|22|100|Panchayati Raj, Municipalities & Constitutional/Statutory Bodies|91.4%|3.04|
|27|100|Union & State Executive, Parliament & Legislative Procedures|90.5%|2.59|

## Indian Economy & Agriculture

|Rank|Add for|Unit|Appearance|Mean questions|
|---:|---|---|---:|---:|
|28|100|External Sector, Bretton Woods Institutions & Indian Agriculture|91.1%|2.49|
|33|110|Fiscal Policy, Taxation, Five-Year Plans & Poverty/Employment|91.0%|2.37|


## Optional stress test

At 90% accuracy, keep the 37 units above for a 110 target and add **Physical Geography** (geomorphology, climatology and oceanography) as unit 38 to cover the weakest historical mix. For 100, add Physical Geography and the diseases and applied biology unit to the 32-unit plan. This uses no study-hour budget.

| Target | Units | Lowest past cycle mean | Clustered-error chance | Mean of lowest 10% |
|---|---:|---:|---:|---:|
|100|32|92.7|74.7%|87.8|
|100|34|100.5|85.2%|91.5|
|110|37|107.5|75.2%|97.1|
|110|38|110.9|80.9%|99.1|

**Historical replay** uses [rolling origins](https://otexts.com/fpptr/tscv.html). Each selection only saw earlier papers. Here are the conditional held-out means at 90% accuracy. Yield adds the same number of units as the extension, ranked by forecast question count.

|Cycle|100 expanded|100 extended|100 yield|110 expanded|110 extended|110 yield|
|---|---:|---:|---:|---:|---:|---:|
|67th|100.53|100.53|100.53|105.73|105.73|105.73|
|68th|86.67|86.67|86.67|106.60|106.60|106.60|
|69th|76.27|76.27|76.27|92.73|92.73|92.73|
|70th|100.10|107.90|107.90|110.93|113.10|113.10|
|71st|99.67|101.40|103.13|112.67|116.13|116.13|

The extension tied the equal-size comparator for 110 and scored slightly lower for 100. The first table uses training cycles to choose the extension. Its cycle minima cannot establish future performance. Five overlapping training windows and no observed personal scores are insufficient to calibrate success probabilities.

### Mathematics and assumptions

- For n covered questions and K correct, net marks equal (4K − n)/3. The [beta-binomial distribution](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.betabinom.html) models a shared random accuracy across each paper. With mean p and assumed pairwise correlation ρ = 0.02, the two beta shapes are 49p and 49(1−p). This multiplies count variance by 1 + (n−1)ρ relative to independent answers. The [overdispersion model](https://pmc.ncbi.nlm.nih.gov/articles/PMC5434808/) motivates this sensitivity analysis. The correlation is illustrative.
- Average the discrete distributions over the 1,024 forecast mixes. The lower-tail mean includes only enough probability at the boundary to fill 10%, following [Rockafellar and Uryasev on discrete tail risk](https://sites.math.washington.edu/~rtr/papers/rtr187-CVaR2.pdf). The average deficit is E[max(target − score, 0)].
- Following [robust optimization](https://web.mit.edu/dbertsim/www/papers/Robust%20Optimization/Tractable%20stochastic%20analysis%20in%20high%20dimensions%20via%20robust%20optimization.pdf), use [binary linear optimization](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html) to keep the buffered selection and minimize additional units. Require covered questions times (4p − 1)/3 to meet target in each training cycle. The 70th sittings are averaged. Maximize forecast volume among equal-size solutions. When infeasible, the interface reports the full-coverage floor.
- Reproduce the comparison with `python -m scripts.validate_score_plan`. Each unit row lists target, minimum size, minimum marks, buffer size increment, buffered marks, extension increment, extended marks and equal-size yield marks.
