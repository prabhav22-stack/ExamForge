"""Run against a local production build on 3181 with a disposable ledger only.
Set EXAMFORGE_ISOLATED_E2E=1 and run pytest tests/test_web_journey.py.
Requires Playwright with Chromium and a 20-question Learn default.
"""
import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("EXAMFORGE_ISOLATED_E2E") != "1",
    reason="Requires isolated frontend + backend with a disposable ledger",
)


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
        page.get_by_text("Confirm & Grade", exact=True).click()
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
