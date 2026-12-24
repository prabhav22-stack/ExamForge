"""Run against a local production build on 3181 with a disposable ledger only.
Set EXAMFORGE_ISOLATED_E2E=1 and run pytest tests/test_web_journey.py.
Requires Playwright with Chromium and a 20-question Learn default.
"""
import csv
import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("EXAMFORGE_ISOLATED_E2E") != "1",
    reason="Requires isolated frontend + backend with a disposable ledger",
)


@pytest.mark.parametrize("width", [320, 1280])
def test_practice_setup(width):
    from playwright.sync_api import sync_playwright, expect

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": width, "height": 820})
        page.set_default_timeout(15000)
        requests = []
        page.on("request", lambda r: requests.append(r.url))
        origin = "http://127.0.0.1:3181"
        assert page.request.delete(origin + "/api/v1/practice/session/draft").ok
        page.goto(origin + "/practice", wait_until="networkidle")
        mode = page.get_by_role("group", name="Practice mode")
        count = page.get_by_role("spinbutton", name="Questions")
        count.fill("151")
        expect(page.locator(".ef-launch button")).to_be_disabled()
        count.fill("7")
        page.get_by_role("button", name="Hindi", exact=True).click()
        mode.get_by_role("button", name="QB Practice").click()
        page.wait_for_timeout(400)
        assert not any("/qb/facts" in url for url in requests)
        page.get_by_text("Facts to Remember", exact=True).click()
        expect(page.get_by_text("Showing ", exact=False).last).to_be_visible()
        mode.get_by_role("button", name="Timed").click()
        count.fill("7")
        expect(page.locator(".ef-clock-options strong")).to_contain_text("10 min")
        minutes = page.get_by_label("Minutes", exact=True)
        minutes.fill("0")
        start = page.get_by_role("button", name="Start timed set")
        expect(start).to_be_disabled()
        minutes.fill("6")
        mode.get_by_role("button", name="Learn").click()
        expect(count).to_have_value("7")
        expect(page.get_by_role("button", name="Hindi", exact=True)).to_have_attribute("aria-pressed", "true")
        mode.get_by_role("button", name="Timed").click()
        expect(minutes).to_have_value("6")
        assert page.evaluate("document.documentElement.scrollWidth") <= width
        with page.expect_response("**/practice/session/start") as response:
            start.click()
        assert response.value.json()["duration_limit_sec"] == 360
        expect(page.locator(".ef-exam-topbar")).to_contain_text("1 of 7")
        language = page.get_by_role("combobox", name="Question language")
        expect(language).to_have_value("Hindi")
        language.select_option("English")
        page.keyboard.press("Tab")
        page.get_by_text("Pause", exact=True).click()
        resume = page.get_by_role("button", name="Resume session")
        expect(resume).to_be_focused()
        resume.click()
        expect(language).to_have_value("English")
        assert page.evaluate("document.documentElement.scrollWidth") <= width
        browser.close()


@pytest.mark.parametrize("width", [390, 1440])
def test_resume_grade_report(width):
    from playwright.sync_api import sync_playwright, expect

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": width, "height": 850})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("response", lambda r: errors.append(r.url) if r.status >= 400 else None)
        page.set_default_timeout(20000)
        origin = "http://127.0.0.1:3181"
        assert page.request.delete(origin + "/api/v1/practice/session/draft").ok
        page.goto(origin + "/practice")
        page.get_by_text("Start practice").first.click()
        runner = page.locator(".ef-exam-topbar")
        runner.wait_for()
        if width < 640:
            palette = runner.get_by_role("button", name="Questions")
            palette.click()
            drawer = page.get_by_role("dialog", name="Question navigator")
            expect(drawer.get_by_role("button", name="Close", exact=True)).to_be_focused()
            page.keyboard.press("Escape")
            expect(palette).to_be_focused()
        page.keyboard.press("1")
        page.keyboard.press("m")
        selected = page.locator("button[aria-pressed=true]").first
        choice = selected.text_content()
        page.keyboard.press("ArrowRight")
        expect(runner).to_contain_text("2 of 20")
        assert page.evaluate("document.documentElement.scrollWidth") <= width
        page.get_by_text("Pause", exact=True).click()
        runner.wait_for(state="hidden")
        page.goto(origin)
        page.get_by_text("Resume session", exact=True).click()
        expect(runner).to_contain_text("2 of 20", timeout=15000)
        page.keyboard.press("ArrowLeft")
        expect(selected).to_have_text(choice)
        runner.get_by_text("Review" if width < 640 else "Review & submit", exact=True).click()
        confirm = page.get_by_role("dialog", name="Ready to submit?")
        expect(confirm).to_be_visible()
        confirm.get_by_text("First marked question").click()
        expect(runner).to_contain_text("1 of 20")
        runner.get_by_text("Review" if width < 640 else "Review & submit", exact=True).click()
        confirm.get_by_text("Confirm & Grade", exact=True).click()
        expect(page.get_by_text("Marked (1)", exact=True)).to_be_visible(timeout=15000)
        page.get_by_text("Blank (19)", exact=True).click()
        page.get_by_text("Report a problem", exact=True).first.click()
        page.get_by_text("Save report", exact=True).first.click()
        expect(page.get_by_text("Saved to your ledger", exact=True).first).to_be_visible()
        assert not errors
        browser.close()


@pytest.mark.parametrize("width", [390, 1440])
def test_tutor_shortcuts_and_research_card(width):
    from playwright.sync_api import sync_playwright, expect

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": width, "height": 850})
        origin = "http://127.0.0.1:3181"
        page.set_default_timeout(20000)
        page.goto(origin)
        prompt = page.get_by_role("textbox", name="Ask Study Tutor")
        prompt.fill("How many questions are there in BPSC Prelims?")
        prompt.press("Enter")
        expect(page.get_by_text("48 seconds", exact=False).first).to_be_visible(timeout=15000)
        assert "Prelims" not in page.url
        page.keyboard.press("Control+k")
        search = page.get_by_role("combobox", name="Search the workspace")
        search.fill("100 correct, 30 wrong, 15 skipped, 5 blank")
        search.press("ArrowDown")
        search.press("Enter")
        expect(page.get_by_text("88.33 marks", exact=False).first).to_be_visible(timeout=15000)
        assert "correct" not in page.url
        page.goto(origin + "/syllabus")
        page.get_by_text("How the forecast works", exact=False).first.click()
        page.get_by_text("V5 experiment", exact=False).first.click()
        expect(page.get_by_text("Worst regret ↓")).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth") <= width
        browser.close()


@pytest.mark.parametrize("width", [390, 1366])
def test_workspace_controls(width):
    from playwright.sync_api import sync_playwright, expect

    origin = "http://127.0.0.1:3181"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": width, "height": 850})
        page.set_default_timeout(15000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(origin + "/practice")
        page.get_by_text("Focus on branches or units", exact=False).first.click()
        search = page.get_by_label("Filter units by name")
        search.fill("zzzzzz")
        expect(page.get_by_text("No units match.", exact=False)).to_be_visible()
        page.get_by_text("Clear filters", exact=True).click()
        expect(search).to_have_value("")
        page.goto(origin+"/settings")
        target = page.locator('input[type=number]').first
        expect(page.get_by_text("Save settings", exact=True)).to_be_enabled()
        original = target.input_value()
        expect(page.get_by_text("Undo changes")).to_have_count(0)
        target.fill("88" if original != "88" else "89")
        page.get_by_text("Undo changes").click()
        expect(target).to_have_value(original)
        page.goto(origin+"/syllabus")
        page.locator(".ef-sections").get_by_text("Score plan",exact=True).click()
        checklist = page.get_by_role("region", name="Study checklist")
        expect(checklist).to_be_visible()
        page.get_by_label("Filter study checklist").fill("Algebra")
        tick = page.get_by_role("checkbox", name="Reviewed Logical Reasoning", exact=False).last
        tick.check()
        expect(checklist).to_contain_text("1 of")
        page.reload()
        expect(checklist).to_contain_text("1 of")
        page.get_by_text("Only remaining", exact=True).click()
        expect(tick).to_have_count(0)
        page.keyboard.press("Control+k")
        page.get_by_role("combobox",name="Search the workspace").fill("Bihar Modern History")
        page.get_by_role("option",name="Get revision notes",exact=False).click()
        # The initial notes query builds the local retrieval index on a cold API.
        reader_button = page.get_by_role("button", name="Reading view", exact=True)
        expect(reader_button).to_be_visible(timeout=45000)
        reader_button.click()
        reader = page.get_by_role("dialog",name="Reading view")
        expect(reader).to_contain_text("PYQ evidence")
        assert "Bihar" not in page.url
        page.keyboard.press("Escape")
        expect(reader).to_have_count(0)
        assert page.evaluate("document.documentElement.scrollWidth") <= width
        assert not errors
        browser.close()


@pytest.mark.parametrize("width", [390, 1366])
def test_syllabus_priority_index(width):
    from playwright.sync_api import sync_playwright, expect

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": width, "height": 850})
        page.set_default_timeout(15000)
        page.goto("http://127.0.0.1:3181/syllabus")
        rows = page.locator("article button[aria-expanded]")
        expect(rows).to_have_count(43)
        expect(rows.first).to_contain_text("#1")
        rows.first.click()
        expect(page.get_by_text("#1 overall", exact=False)).to_be_visible()
        expect(page.get_by_text("Subtopics by appearance")).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth") <= width
        page.get_by_label("Filter units by subject").select_option("HISTORY")
        expect(rows.first).to_contain_text("#1")
        page.get_by_label("Order units by").select_option("probability")
        with page.expect_download() as download:
            page.get_by_role("button", name="Export CSV").click()
        with open(download.value.path(), encoding="utf-8-sig") as f:
            units = list(csv.DictReader(f))
        assert len(units) == rows.count() > 1
        probs = [float(u["Appearance probability"].rstrip("%")) for u in units]
        assert probs == sorted(probs, reverse=True)
        search = page.get_by_label("Search syllabus units")
        search.fill("zzzzzzzz")
        page.get_by_role("button", name="Show all units").click()
        search.fill("Algebra")
        page.get_by_role("checkbox", name="Reviewed Logical Reasoning").check()
        page.get_by_role("button", name="Remaining", exact=True).click()
        expect(page.get_by_role("checkbox", name="Reviewed Logical Reasoning")).to_have_count(0)
        page.locator(".ef-sections").get_by_text("Score plan", exact=True).click()
        expect(page.get_by_role("region", name="Study checklist")).to_contain_text("1 of")
        browser.close()


@pytest.mark.parametrize("width", [320, 1366])
def test_study_navigation_and_mode_examples(width):
    from playwright.sync_api import sync_playwright, expect

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width":width, "height":800})
        page.set_default_timeout(15000)
        page.goto("http://127.0.0.1:3181/practice", wait_until="networkidle")
        expect(page.get_by_role("group", name="Practice mode").get_by_role("button")).to_have_count(6)
        page.get_by_role("button", name="Reset all filters").click()
        expect(page.locator(".ef-subject-list button[aria-pressed=true]")).to_have_count(0)
        if width < 768:
            nav = page.get_by_role("navigation", name="Mobile study navigation")
            button = page.get_by_text("Start practice", exact=False).first
            button.evaluate("element => element.scrollIntoView({block:'center',behavior:'instant'})")
            launch = button.bounding_box()
            assert launch["y"] + launch["height"] <= nav.bounding_box()["y"]
            nav.get_by_role("button", name="More").click()
            page.get_by_role("dialog", name="More study tools").get_by_text("Study Tutor").click()
        else:
            page.get_by_role("link", name="Study Tutor", exact=True).click()
        page.get_by_role("button", name="Notes", exact=True).click()
        page.get_by_role("button", name="Try an example").click()
        prompt = page.get_by_role("textbox", name="Ask Study Tutor")
        assert "PYQs" in prompt.input_value()
        page.get_by_role("button", name="Clear", exact=True).click()
        expect(prompt).to_have_value("")
        page.keyboard.press("Control+k")
        page.get_by_role("combobox", name="Search the workspace").fill("Algebra")
        page.get_by_role("option", name="Search syllabus for").click()
        expect(page.get_by_label("Search syllabus units")).to_have_value("Algebra")
        expect(page.locator("article button[aria-expanded]").first).to_contain_text("Algebra")
        assert page.evaluate("document.documentElement.scrollWidth") <= width
        browser.close()


@pytest.mark.parametrize("width", [360, 1280])
def test_today_and_replay_controls(width):
    from playwright.sync_api import sync_playwright, expect

    origin = "http://127.0.0.1:3181"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": width, "height": 812})
        page.set_default_timeout(15000)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(origin)
        page.get_by_label("Activity period").select_option("28")
        plan = page.get_by_role("region", name="24-day revision plan")
        plan.get_by_label("Plan day").select_option("1")
        expect(plan.locator("article")).to_have_count(4)
        for name in ("Current Affairs", "History", "General Science", "Bihar Special"):
            card = plan.locator("article").filter(has=page.get_by_role("heading", name=name, exact=True))
            expect(card.get_by_role("button")).to_contain_text(name)
            expect(card).to_contain_text("15 min timed")
        expect(page.get_by_role("button", name="Timed mix")).to_have_count(0)
        assert page.evaluate("document.documentElement.scrollWidth") <= width
        page.get_by_role("link", name="Edit daily goal").click()
        goal = page.get_by_label("Daily question goal")
        expect(goal).to_be_visible()
        original = goal.input_value()
        goal.fill("93" if original != "93" else "94")
        page.once("dialog", lambda d: d.dismiss())
        page.get_by_role("link", name="Today", exact=True).click()
        expect(goal).to_be_visible()
        page.get_by_text("Undo changes", exact=True).click()
        expect(goal).to_have_value(original)
        page.goto(origin+"/syllabus?tab=Score+plan")
        risk = page.get_by_role("progressbar", name="Chance with clustered errors")
        expect(risk).to_be_visible()
        before = float(risk.get_attribute("value"))
        page.get_by_label("Accuracy outside your list").select_option("60")
        page.get_by_label("Study budget").select_option("39")
        assert float(risk.get_attribute("value")) > before
        page.get_by_text("How to read these odds").click()
        expect(page.get_by_text("split between its sittings", exact=False)).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth") <= width
        assert not errors
        browser.close()


def test_subject_plan_and_ledger():
    from playwright.sync_api import sync_playwright, expect

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 390, "height": 850})
        page.set_default_timeout(25000)
        origin = "http://127.0.0.1:3181"
        assert page.request.delete(origin + "/api/v1/practice/session/draft").ok
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(origin)
        plan = page.get_by_role("region", name="24-day revision plan")
        plan.get_by_label("Plan day").select_option("1")
        expect(plan.locator("article")).to_have_count(4)
        assert page.evaluate("document.documentElement.scrollWidth") <= 390
        plan.get_by_label("Questions per subject").select_option("20")
        with page.expect_response("**/practice/session/start") as first_draw:
            plan.get_by_role("button", name="Start History").click()
        first_questions = first_draw.value.json()["questions"]
        runner = page.locator(".ef-exam-topbar")
        expect(runner).to_contain_text("1 of 20")
        page.keyboard.press("2" if first_questions[0]["correct_option"] == "A" else "1")
        runner.get_by_text("Review", exact=True).click()
        page.get_by_text("Confirm & Grade", exact=True).click()
        expect(page.get_by_text("What to focus on next")).to_be_visible()
        page.get_by_text("View mistakes in test ledger", exact=False).click()
        expect(page.locator("details[open] article").first).to_be_visible()
        expect(page.locator(".ledger details[open] summary")).to_contain_text("History")
        expect(page.get_by_role("heading", name="Mistake heatmap")).to_be_visible()
        page.get_by_label("Ledger subject").select_option("HISTORY")
        page.get_by_label("Revision cycle").select_option("1")
        expect(page.locator(".ledger details").first).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth") <= 390
        page.goto(origin + "/practice")
        plan.get_by_label("Plan day").select_option("14")
        expect(plan.get_by_text("Earlier misses", exact=False).first).to_be_visible()
        with page.expect_response("**/practice/session/start") as second_draw:
            plan.get_by_role("button", name="Start History").click()
        second_questions = second_draw.value.json()["questions"]
        overlap = {q["question_id"] for q in first_questions} & {q["question_id"] for q in second_questions}
        assert overlap == {first_questions[0]["question_id"]}
        expect(page.get_by_text("earlier misses to revisit", exact=False)).to_be_visible()
        expect(runner).to_contain_text("1 of 25")
        runner.get_by_text("Review", exact=True).click()
        page.get_by_text("Confirm & Grade", exact=True).click()
        expect(page.get_by_text("Previously missed", exact=False).first).to_be_visible()
        page.get_by_text("Return to Studio", exact=True).click()
        expect(plan.get_by_label("Plan day")).to_have_value("14")
        assert not errors
        browser.close()


@pytest.mark.parametrize("width", [320, 1440])
def test_plan_checklist_and_tracker(width):
    from playwright.sync_api import sync_playwright, expect

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": width, "height": 850})
        origin = "http://127.0.0.1:3181"
        page.goto(origin + "/practice?day=1")
        plan = page.get_by_role("region", name="24-day revision plan")
        expect(plan.locator("article h3")).to_have_text(["History", "General Science", "Current Affairs", "Bihar Special"])
        expect(plan.locator("article").nth(2)).to_contain_text("1 h 30 min")
        with page.expect_response("**/plan/1/study"):
            plan.get_by_label("Select all").check()
        expect(plan.get_by_text("4 of 4 studied")).to_be_visible()
        with page.expect_response("**/plan/1/study"):
            plan.get_by_label("Clear all").uncheck()
        with page.expect_response("**/plan/1/study"):
            plan.get_by_label("History studied").check()
        page.reload()
        expect(plan.get_by_label("History studied")).to_be_checked()
        plan.get_by_role("link", name="24-day plan").click()
        expect(page.locator(".atlas-phase details")).to_have_count(24)
        page.get_by_role("button", name="105 themes").click()
        expect(page.locator(".tracker-row")).to_have_count(106)
        page.get_by_label("Search plan").fill("Indus Valley")
        expect(page.locator(".tracker-row")).to_have_count(2)
        expect(page.locator(".tracker-row a[data-done=true]")).to_have_count(1)
        assert page.evaluate("document.documentElement.scrollWidth") <= width
        page.locator(".tracker-row a").nth(1).click()
        expect(plan.get_by_label("Plan day")).to_have_value("14")
        plan.get_by_label("Plan day").select_option("1")
        with page.expect_response("**/plan/1/study"):
            plan.get_by_label("History studied").uncheck()
        browser.close()


def test_schedule_calendar():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 360, "height": 815})
        page.goto("http://127.0.0.1:3181/plan")
        with page.expect_download() as download:
            page.get_by_role("button", name="Export calendar").click()
        data = download.value.path().read_text(encoding="utf8")
        assert data.count("BEGIN:VEVENT") == data.count("BEGIN:VALARM") == 24
        assert "20261223" in data and "20270115" in data
        assert page.evaluate("document.documentElement.scrollWidth") <= 360
        browser.close()
