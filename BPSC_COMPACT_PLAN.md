# 72nd BPSC · Compact plan for 110

Use **39 units** if you can answer unfamiliar covered questions at 90% accuracy and skip everything else. That saves two units over the earlier shift-protection rule. The 69th replay has only 0.93 marks of headroom. The method and size were chosen after looking at the outcomes. No pass is assured.

**A shorter study list depends on what you already know.** A 31-unit list needs about 70% accuracy on all other mapped questions. At 70% outside accuracy its lowest conditional mean is only 110.07. Try 34 units for more margin at that accuracy. Count errors, skips and blanks when checking fresh mock performance. The app credits no outside answers by default.

|Units|Lowest mean with explicit skips outside|Minimum outside accuracy to reach 110 everywhere|
|---:|---:|---:|
|25|67.60|77.2%|
|28|75.40|75.0%|
|30|82.33|72.2%|
|31|86.67|69.9%|
|32|90.13|67.6%|
|34|94.47|63.9%|
|36|100.53|55.9%|
|37|102.27|52.7%|
|38|106.60|41.0%|
|39|110.93|Skip all|

The third column assumes you attempt every remaining classified question. Percentages are rounded up. For 30 units on the 69th, 95 covered slots at 90% contribute 82.33 marks. The remaining 44 mapped slots must add 27.67 net marks. This requires a mean net yield of 0.629 per outside slot, equivalent to 72.2% accuracy if attempting all 44. Unmapped questions always earn zero. [The official scoring rule](https://bpsc.bihar.gov.in/wp-content/uploads/BPSC_content/Notices/Advertisement-Integrated-72th-CCE-PT_BPSC-20260505-p1euvo.pdf#page=6) gives expected net yield (4p − 1)/3 at accuracy p.

## How much can scores vary?

Under the 39-unit scenario above, every replayed sitting has a mean above 110. Individual results can still fall short. At 90% accuracy with explicit skips elsewhere, the modeled chance of scoring at least 110 is **87.9%** for independent answers and **78.9%** when errors cluster. The lowest 10% of scores in the clustered model average **98.3 marks**.

In **Syllabus → Score plan → Compact plan**, change the study budget or outside accuracy to compare the two estimates. The suggested budget is the smallest tested size with at least 80% modeled odds under clustered errors. The 80% level is a planning choice.

Both estimates use the exact distribution of correct counts. Independent answers use a binomial model. The clustered model uses a beta-binomial distribution with an illustrative within-group correlation of 0.02. When outside questions are attempted, the engine combines the two groups by convolution, assuming independent group accuracies. For each sitting, `k` correct among `n` attempts gives `4k − n` thirds of a mark. Each cycle has equal weight, split evenly between its sittings. These are conditional historical scenarios. The correlation has not been fitted to personal results.

## Replay with 39 units and zero outside credit

|Held-out sitting|Covered slots|Conditional mean|
|---|---:|---:|
|67th|133|115.27|
|68th|141|122.20|
|69th|128|110.93|
|70th|144|124.80|
|70th re-exam|136|117.87|
|71st|136|117.87|

The 70th cycle counts only if both sittings meet the threshold. The first training paper is the 66th. In each [forward replay](https://otexts.com/fpptr/tscv.html), use only prior paper counts, weight each cycle equally and take the strongest unit in every subject. Rank the rest by mean questions divided by the average for a unit in its subject. This heuristic hedges against a change in subject weight. It changes which units are selected each year. Raw historical yield needed 40, relative yield 39. We explored alternative rankings, including recency, volatility, breadth and frequency. Because of [model selection bias](https://jmlr.csail.mit.edu/papers/v11/cawley10a.html), five retrospective cycles provide no independent validation of the winning rule.

**Fixed-list limit.** A [binary integer program](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html) minimizes the sum of 43 binary choices with at least one unit per subject and at least 127 covered questions per sitting. Even with advance knowledge, one fixed list needs 36 units across the six held-out sittings. The same minimum holds for all seven papers. This is an in-sample feasibility bound only. Under rolling selection, 36 units at 90% with skips scored a low of 100.53.

## Study order using all completed cycles

Take the first k rows for a k-unit budget. These are full units. No assumption is made about study hours or uniform unit size. Check outside-list performance using unfamiliar timed questions before shortening the plan. [Retrieval practice research](https://pmc.ncbi.nlm.nih.gov/articles/PMC10229024/) supports testing with feedback. It does not establish a specific personal accuracy.

|Rank|Subject|Unit|
|---:|---|---|
|1|Current Affairs & Macro Reports|Union & Bihar Budgets, Economic Surveys & Macro Reports|
|2|Quantitative & Mental Ability|Logical Reasoning, Number Series, Algebra, Geometry & Mensuration|
|3|Bihar Special (Static)|Bihar Physical Geography, Rivers, Soils, Agro-Climate & Minerals|
|4|History & Freedom Struggle|Ancient India (Pre-History to Post-Gupta)|
|5|General Science & Tech|Biology: Cell Biology, Genetics, Biotech & Plant Physiology|
|6|Geography & Environment|Indian Geography (Physiography, Drainage, Monsoon, Soils & Crops)|
|7|Indian Economy & Agriculture|External Sector, Bretton Woods Institutions & Indian Agriculture|
|8|Indian Polity & Governance|Constitutional Framework, Preamble, Fundamental Rights & DPSP|
|9|Current Affairs & Macro Reports|National Policies, Flagship Schemes, Bills & Portals|
|10|Current Affairs & Macro Reports|National & International Awards, Honours & Sports|
|11|General Science & Tech|Chemistry: Acids, Bases, Salts, Metals, Alloys & Metallurgy|
|12|General Science & Tech|Physics: Mechanics, Gravitation, Fluids, Heat & Sound|
|13|Indian Polity & Governance|Panchayati Raj, Municipalities & Constitutional/Statutory Bodies|
|14|Indian Economy & Agriculture|Fiscal Policy, Taxation, Five-Year Plans & Poverty/Employment|
|15|History & Freedom Struggle|Medieval India (Sultanate, Mughals & Bhakti-Sufi)|
|16|History & Freedom Struggle|Peasant, Tribal & Bihar-Linked Freedom Movements|
|17|General Science & Tech|Biology: Human Systems, Blood, Hormones & Nutrition|
|18|Indian Polity & Governance|Union & State Executive, Parliament & Legislative Procedures|
|19|Current Affairs & Macro Reports|International Summits, Diplomacy & Global Events|
|20|Geography & Environment|World Geography, Strategic Straits, Borders & Mapping|
|21|History & Freedom Struggle|Constitutional Talks, Subhas Bose, INA & Independence (1927–1947)|
|22|History & Freedom Struggle|Gandhian Mass Movements & Peasant Politics (1917–1942)|
|23|Current Affairs & Macro Reports|Bihar Current Affairs, State Schemes & Infrastructure|
|24|Geography & Environment|Minerals, Energy, Environment, Ecology & Biodiversity|
|25|History & Freedom Struggle|Socio-Religious Reforms, Colonial Press & Education|
|26|General Science & Tech|Chemistry: Atomic Structure, Periodic Table & Physical Chemistry|
|27|Current Affairs & Macro Reports|Recent Books, Authors, Important Days & Themes|
|28|Current Affairs & Macro Reports|Current Space, Defence Exercises, Missiles & Emerging Tech|
|29|Current Affairs & Macro Reports|Important Appointments, Constitutional Heads & Persons in News|
|30|General Science & Tech|Physics: Optics, Light, Nuclear Physics & Semiconductors|
|31|General Science & Tech|Biology: Human Diseases, Pathogens, Immunity & Applied Science|
|32|General Science & Tech|Chemistry: Organic Compounds, Fuels, Polymers & Everyday Chemistry|
|33|General Science & Tech|Physics: SI Units, Instruments, Electricity & Magnetism|
|34|Bihar Special (Static)|Bihar Census 2011, Administrative Divisions & Legislature|
|35|History & Freedom Struggle|British Expansion, Revenue Systems & 1857 Revolt|
|36|Geography & Environment|Physical Geography (Geomorphology, Climatology & Oceanography)|
|37|Bihar Special (Static)|Bihar Art, Architecture, Culture & Personalities (Static)|
|38|History & Freedom Struggle|INC Early Phase, Swadeshi & Revolutionary Movement (1885–1916)|
|39|Indian Polity & Governance|Judiciary, Centre–State Federalism & Emergency Provisions|
|40|Indian Economy & Agriculture|Macroeconomics, National Income, Inflation, RBI & Banking|
|41|Current Affairs & Macro Reports|Contemporary Environment, Ramsar Sites, Reserves & Climate Events|
|42|Quantitative & Mental Ability|Arithmetic Word Problems, Percentages, Ratio, Interest & TSD|
|43|Current Affairs & Macro Reports|Global & National Indices, Rankings & Institutional Reports|
