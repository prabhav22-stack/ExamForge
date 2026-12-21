# ExamForge usability review

Scope includes Today, Practice, the exam runner, Study Tutor, Revision, Performance, Syllabus, the score planner, Settings and shared navigation. This review used an isolated account. Priorities reflect the cost of an interruption during a study session.

| Area | Friction observed | Change | What to verify with real use |
|---|---|---|---|
| Navigation | The planner took several steps to reach and some mobile tabs fell outside the viewport. | Added direct score-plan links, visible wrapping tabs, a compact tablet rail and a return-to-top control on long pages. | Check one-handed use on physical devices and screen-reader navigation. |
| Today | Long subject names competed with the river illustration. A new account opened to an empty chart. | Separated subject names, reduced ornament around secondary metrics and linked the empty state to practice. | Check the longest Hindi subject labels at large text sizes. |
| Practice | Subject, branch and unit pills were hard to distinguish. The launch button could be several screens away. | Separated subjects into selectable rows with counts, grouped optional filters, added a unit search and kept the launch action in reach. | Pool sizes remain estimates until all additional filters are applied. |
| Exam runner | Position in the question list could be mistaken for completion. | Added a response bar with separate answered, skipped and remaining counts. Desktop shortcuts follow the shortcut preference. | Try long stems, a timed paper and interruptions on a physical phone. |
| Study Tutor | Long answers competed with chat controls. Saving an entire conversation was excessive for a single answer. | Added a focused answer reader, Markdown download, mode-specific prompts and direct revision notes from search. | The reader covers answer text. Interactive exercises and structured extras stay in the conversation. |
| Revision | The same empty state appeared when a filter excluded everything and when the queue was clear. | Added filter recovery, specific bookmark and note states, and a practice link. | Check a large saved collection with a populated account. |
| Performance | Empty statistics offered little guidance. | Added a baseline practice action and made all sections visible at phone widths. | Review chart comprehension with learners after several sessions. |
| Syllabus | Switching tabs lost the location on reload. | Tabs update the URL, so Back and Forward can restore a section. | Exercise shared links from outside the app. |
| Score plan | It was hard to resume a long list or find a single unit. | Added search, a review checklist, per-subject counts and a remaining-only filter. | Checklist state is per browser and per unit for this exam. Clearing browser data removes it. It has no effect on forecasts. |
| Settings | Long forms separated editing from saving. | Added section links, an unsaved-changes bar, undo and a browser unload warning. | In-app navigation can still leave unsaved edits behind. Save before switching screens. |

## Verification

Production Next.js build, ESLint and Chromium checks against a disposable ledger. The browser journeys in `tests/test_web_journey.py` cover practice, pause and resume, reporting, search, the tutor, the forecast, unit filtering, settings undo, checklist persistence and reading view. The visual pass additionally covered narrow, tablet and desktop layouts with enlarged text and high contrast. These are engineering checks. No user interviews, physical-device testing or accessibility certification were performed.
