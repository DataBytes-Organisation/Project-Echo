/**
 * The admin requests page renders stored user input. A username is free text:
 * nothing in the HMI constrains it, and the backend schema declares it as a bare
 * `str` with no pattern or length limit. The page is only ever loaded by an
 * administrator, so markup that reaches the DOM runs with an admin session in
 * front of it.
 *
 * These tests extract the page's own render code and execute it against a real
 * DOM, rather than re-implementing it, so they fail if someone reintroduces
 * innerHTML interpolation here. They fail against the version of this page that
 * was on main before this change.
 */

import assert from "node:assert/strict";
import test from "node:test";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { JSDOM } from "jsdom";

const here = path.dirname(fileURLToPath(import.meta.url));
const pagePath = path.join(here, "..", "public", "pages", "admin", "admin-request.html");

const PAYLOAD = '<img src=x onerror="window.__XSS__ = true">';

function extractBlock(html, opener) {
  const start = html.indexOf(opener);
  assert.ok(start >= 0, `could not find "${opener}" in admin-request.html`);
  let depth = 0;
  for (let i = html.indexOf("{", start); i < html.length; i += 1) {
    if (html[i] === "{") depth += 1;
    else if (html[i] === "}") {
      depth -= 1;
      if (depth === 0) return html.slice(start, i + 1);
    }
  }
  return assert.fail("unbalanced braces in the render block");
}

async function renderRows(overrides = {}) {
  const html = await readFile(pagePath, "utf8");
  const block = `${extractBlock(html, "data.forEach(item => {")});`;
  const dom = new JSDOM("<!doctype html><table><tbody id='data-body'></tbody></table>");
  const { document } = dom.window;
  const dataBody = document.getElementById("data-body");
  const data = [{
    _id: "req-1",
    username: "plain-user",
    animal: "Koala",
    requestingToChange: "name",
    initial: "a",
    modified: "b",
    source: "seed",
    date: "2026-12-02",
    status: "approved",
    ...overrides,
  }];
  const createDropdown = () => document.createElement("span");
  const render = new Function("document", "dataBody", "data", "createDropdown", block);
  render(document, dataBody, data, createDropdown);
  return dataBody;
}

test("a username containing markup is shown as text, not parsed into elements", async () => {
  const dataBody = await renderRows({ username: PAYLOAD });
  assert.equal(
    dataBody.querySelectorAll("img").length,
    0,
    "the username was parsed as HTML and created an element",
  );
  assert.equal(
    dataBody.querySelector("button.dropdown-toggle").textContent.trim(),
    PAYLOAD,
  );
});

test("a username containing a quote does not break out of data-user-id", async () => {
  const dataBody = await renderRows({ username: PAYLOAD });
  for (const selector of ["button.dropdown-toggle", "button.suspend-btn", "button.ban-btn"]) {
    const el = dataBody.querySelector(selector);
    assert.ok(el, `${selector} should still be rendered`);
    assert.equal(
      el.getAttribute("data-user-id"),
      PAYLOAD,
      `${selector} lost part of the username, so suspend and ban would act on the wrong value`,
    );
  }
});

test("the other request fields are shown as text too", async () => {
  const dataBody = await renderRows({ animal: PAYLOAD, modified: PAYLOAD, source: PAYLOAD });
  assert.equal(dataBody.querySelectorAll("img").length, 0);
  const cells = [...dataBody.querySelectorAll("td")].map((td) => td.textContent.trim());
  assert.ok(cells.includes(PAYLOAD), "the animal field should appear verbatim as text");
});

test("the row still has the structure the click handlers rely on", async () => {
  const dataBody = await renderRows();
  assert.equal(dataBody.querySelectorAll("tr").length, 1);
  assert.equal(dataBody.querySelectorAll("tr > td").length, 9);
  assert.ok(dataBody.querySelector(".dropdown > .dropdown-toggle"));
  assert.equal(dataBody.querySelector(".dropdown-menu").style.display, "none");
  assert.ok(dataBody.querySelector(".dropdown-menu > .suspend-btn"));
  assert.ok(dataBody.querySelector(".dropdown-menu > .ban-btn"));
});
