# ExamForge study tools

## During practice

Open **Paper practice** to print the English paper or save a matching A4 answer sheet with jsPDF. The test clock continues. Use only the choices available for each question. KaTeX renders delimited formulas in the browser. Invalid expressions retain their source text.

Dexie keeps a local backup of active work. When resuming a matching server session, a backup with more elapsed time can restore work within seven days. The server is still needed to start, resume and submit. Use a private browser profile on shared devices.

After submission, open **Revision → Memory review**. TS-FSRS counts questions due for recall by topic. Wrong answers count as Again, correct guesses as Hard, confident correct answers as Easy and other correct answers as Good. Blanks are ignored. These recommendations leave all 24 days, subjects and test rules intact. Clearing site data erases this device's memory history. Use **Export review history** before clearing it.

## Local analysis

Run individual commands from the repository root with uv installed. Files go to `outputs/study-lab` by default. Use a different `--out` directory to separate experiments. Keep exports private. These jobs do not write to the ledger, publish questions or replace the production scoring model.

~~~powershell
python -m uv run --no-project --python 3.12 --with reader python tools/study_lab.py feed
python -m uv run --no-project --python 3.12 --with fsrs python tools/study_lab.py memory examforge-reviews.json
python -m uv run --no-project --python 3.12 --with fsrs --with fsrs-optimizer python tools/study_lab.py optimize examforge-reviews.json
python -m uv run --no-project --python 3.12 --with girth python tools/study_lab.py calibrate cohort.csv
~~~

- Reader queues official RBI and PIB headlines by URL in `current_affairs_candidates.json`. Check source dates, relevance and facts before writing questions. Existing decisions persist across refreshes. Check stderr for unavailable feeds.
- Py-FSRS produces `memory.json` and `revlog.csv`. The optional optimizer needs substantial repeated review history. Its results stay local.
- Girth estimates Rasch difficulty from a CSV with a header, unique item IDs in column one and one independent respondent per remaining column. Use 0 for incorrect and 1 for correct. Each row must have both outcomes. A single person's repeated attempts cannot serve as a cohort.

## Document and paper imports

~~~powershell
python -m uv run --no-project --python 3.12 --with pymupdf --with pyyaml python tools/study_lab.py pdf source.pdf
python -m uv run --no-project --python 3.12 --with pymupdf --with pyyaml --with docling python tools/study_lab.py pdf source.pdf --engine docling
python -m uv run --no-project --python 3.12 --with pymupdf --with pyyaml --with paddleocr --with paddlepaddle python tools/study_lab.py pdf scan.pdf --engine paddle --lang hi
git clone https://github.com/Udayraj123/OMRChecker.git scratch/OMRChecker
git -C scratch/OMRChecker checkout cb8e168218fa8e47f0cd7c398e2422171ee55f46
python -m uv run --no-project --python 3.12 --with-requirements scratch/OMRChecker/requirements.txt --with opencv-python python tools/study_lab.py omr sheet.png --count 25 --checker scratch/OMRChecker
~~~

Try native extraction first. Docling and PaddleOCR may download large models. Review extracted text against the source. For OMR, supply a straight, full-page scan without extra margins and the actual question count (1–150). Compare detected marks with the original before recording answers.

## Deployment checks

Run `npm --prefix apps/web run test:a11y` with a local preview on port 3181 and Edge installed. Set CHROME_CHANNEL for another Playwright browser channel. The axe-core scan checks Today, Plan and Revision at two widths. The offline Python tools, model files and generated outputs belong outside deployed functions. Check team storage in Vercel before publishing.

## Study controls

Use Ctrl+K to jump to the ledger or plan. In a test, open the sliders next to Aa for focus mode, extra spacing, contrast, shortcut settings and local question reports. Aa toggles print size. Answer letters A–E and number keys stay reserved. Undo is available from the confirmation after clearing a choice or removing a bookmark. A replacement answer takes precedence over Undo.

On the plan page, **Export calendar** creates one all-day event per study day with an evening reminder four hours before midnight. Import the file once in your calendar app. Today estimates study time from unchecked blocks. This estimate excludes separate test time. The ledger heatmap counts the four leading missed or skipped topics per test, ranked by recurrence across revisions. The subject filter applies across the three displayed cycles.

A report includes the question ID, issue category, notes and time. Use **Export reports** in the same device and browser profile to retrieve the JSON file. Reports stay on that device until exported or site data is cleared.
