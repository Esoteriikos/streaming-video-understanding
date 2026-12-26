"""The page of ``svu ui`` in a real browser.

    uv run --group browser playwright install chromium
    uv run --group browser pytest tests/test_ui_browser.py

``SVU_BROWSER`` can name an installed browser instead, for example ``msedge``.
"""

import contextlib
import os

import pytest

playwright = pytest.importorskip("playwright.sync_api")

from tests.ui_doubles import answering, film, serving, session  # noqa: E402

expect = playwright.expect
QUESTION = "When is the dog there?"


@pytest.fixture(scope="module")
def path(tmp_path_factory):
    return film(tmp_path_factory.mktemp("ui") / "film.webm")


@pytest.fixture(scope="module")
def browser():
    channel = os.environ.get("SVU_BROWSER", "chromium")
    with playwright.sync_playwright() as p:
        try:
            b = p.chromium.launch(channel=None if channel == "chromium" else channel)
        except playwright.Error as e:
            if "SVU_BROWSER" in os.environ:
                raise
            pytest.skip(f"no browser: {str(e).splitlines()[0]}")
        yield b
        b.close()


@pytest.fixture
def serve():
    """Serves sessions until the page is closed, so that no request is cut off."""
    with contextlib.ExitStack() as running:
        yield lambda s: running.enter_context(serving(s))


@pytest.fixture
def page(browser, serve):
    p = browser.new_page(viewport={"width": 1280, "height": 800})
    p.set_default_timeout(10_000)
    errors, hosts = [], set()
    p.on("console", lambda m: errors.append(m.text) if m.type in ("error", "warning") else None)
    p.on("pageerror", lambda e: errors.append(str(e)))
    p.on("request", lambda r: hosts.add(r.url.split("/")[2].split(":")[0]))
    yield p
    p.close()
    assert errors == []
    assert hosts == {"127.0.0.1"}


def ask(page, text=QUESTION):
    page.get_by_label("Ask about the video").fill(text)
    page.get_by_role("button", name="Ask").click()


def video_time(page):
    return page.locator("video").evaluate("v => v.currentTime")


def until(page, true):
    """Poll from here: the page's own rules forbid evaluating strings inside it."""
    for _ in range(100):
        if true():
            return
        page.wait_for_timeout(100)
    raise AssertionError("waited 10 s in vain")


def until_video_is_ready(page):
    video = page.locator("video")
    until(page, lambda: video.evaluate("v => v.readyState") > 0)


def test_search_choose_a_frame_and_compare_policies(page, serve, path):
    url = serve(session(path))
    page.goto(url)
    expect(page.locator("#model")).to_have_text("No answering model connected: search only")
    expect(page.locator("#stats")).to_contain_text("10 of 10")
    ask(page)
    answer = page.locator("#answer")
    expect(answer).to_contain_text("No answering model is connected.")
    expect(answer).to_contain_text("not an answer")
    frames = page.locator("#frames button")
    assert frames.count() > 0
    assert page.locator("#frames img").first.evaluate("i => i.decode().then(() => i.width)")
    expect(page.get_by_text("supports the answer")).to_be_hidden()

    until_video_is_ready(page)
    frames.first.click()
    expect(page.locator("#caption")).to_contain_text("in memory")
    until(page, lambda: video_time(page) >= 15)
    assert video_time(page) <= 18

    before = page.locator("#track .kept").get_attribute("d")
    page.get_by_role("radio", name="every_n").check()
    expect(page.get_by_role("heading", name="Memory over the video: every_n")).to_be_visible()
    assert page.locator("#track .kept").get_attribute("d") != before
    assert "policy=every_n" in page.url and "q=When" in page.url
    assert page.evaluate("document.documentElement.scrollHeight <= innerHeight")

    page.reload()  # the address holds the view
    expect(page.get_by_role("radio", name="every_n")).to_be_checked()
    expect(page.locator("#answer")).to_contain_text("No answering model is connected.")


def test_keyboard_reaches_the_timeline(page, serve, path):
    s = session(path)
    fate = ["never stored", "forgotten", "in memory"][int(s.timeline()["fate"]["uniform"][-1])]
    url = serve(s)
    page.goto(url)
    until_video_is_ready(page)
    track = page.get_by_role("slider", name="Sampled frames")
    track.focus()
    page.keyboard.press("End")
    expect(track).to_have_attribute("aria-valuetext", f"0:29 (29.5 s), frame 295, {fate}")
    expect(page.locator("#detail")).to_contain_text("Reason:")
    page.keyboard.press("Enter")
    until(page, lambda: video_time(page) > 29)


def test_an_answer_with_its_frames(page, serve, path):
    s = session(path)
    t = next(i.t for i in s.stores["uniform"].items if i.labels == {"dog"})
    reply = f"<img src=x onerror=alert(1)> The dog is there at [t={t:.1f}s]."
    with answering(reply) as (endpoint, _):
        s.model = type(s.model)(endpoint)
        s.model.check()
        url = serve(s)
        page.goto(url)
        ask(page)
        expect(page.locator("#answer .said")).to_have_text(reply)  # shown as text
        assert page.locator("#answer img").count() == 0
        expect(page.locator("#frames .tag")).to_have_count(1)
        assert page.locator("#track .cited").count() == 1


def test_a_live_stream_and_a_phone(page, serve, path):
    page.set_viewport_size({"width": 375, "height": 812})
    url = serve(session(path, live=True, wait=False))
    page.goto(url)
    live = page.get_by_alt_text("Latest sampled frame of the live stream")
    expect(live).to_be_visible()
    expect(page.locator("#stats")).to_contain_text("0, 0 s away")
    ask(page, "When is the street there?")
    page.locator("#frames button").first.click()
    expect(live).to_be_hidden()
    page.get_by_role("button", name="Back to live").click()
    expect(live).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_errors_are_shown(page, serve, path):
    s = session(path)
    s.status, s.error = "failed", "The connection was lost and did not come back."
    url = serve(s)
    page.goto(url)
    expect(page.get_by_role("alert")).to_have_text(s.error)
    ask(page, "Is it raining?")
    expect(page.locator("#answer")).to_be_visible()
