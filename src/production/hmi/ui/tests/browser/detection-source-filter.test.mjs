import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";

class Element {
  constructor() {
    this.children = [];
    this.style = {};
    this.listeners = {};
    this.classList = { add() {}, remove() {} };
    this.textContent = "";
  }
  appendChild(el) { this.children.push(el); return el; }
  setAttribute(key, value) { this[key] = value; }
  addEventListener(key, fn) { this.listeners[key] = fn; }
  querySelector() { return null; }
  remove() {}
}

globalThis.window = { axios: { create() { return { async get() { return { data: [] }; } }; } }, addEventListener() {} };
globalThis.document = {
  readyState: "loading", addEventListener() {}, head: new Element(), body: new Element(),
  createElement: () => new Element(), getElementById: () => null, querySelector: () => null,
};
globalThis.requestAnimationFrame = () => {};
globalThis.getComputedStyle = () => ({ position: "relative" });

class Source {
  constructor() { this.features = []; }
  clear() { this.features = []; }
  addFeature(feature) { this.features.push(feature); }
  getFeatures() { return this.features; }
  getExtent() { return [0, 0, 0, 0]; }
  changed() {}
}
class Layer {
  constructor(options = {}) {
    this.source = options.source || new Source();
    this.visible = true;
    this.style = options.style;
  }
  getSource() { return this.source; }
  set(key, value) { this[key] = value; }
  setZIndex(zIndex) { this.zIndex = zIndex; }
  setVisible(visible) { this.visible = visible; }
  changed() {}
}
class Feature {
  constructor(properties) { this.properties = properties; this.style = null; }
  setId(id) { this.id = id; }
  get(key) { return this.properties[key]; }
  setStyle(style) { this.style = style; }
}
class Style {
  constructor(options) { this.options = options; }
}

globalThis.ol = {
  source: { Vector: Source },
  layer: { Vector: Layer },
  Feature,
  geom: { Point: class { constructor(coords) { this.coords = coords; } } },
  proj: { fromLonLat: (coords) => coords },
  style: {
    Style,
    Circle: Style,
    Fill: Style,
    Stroke: Style,
    Icon: Style,
    Text: Style,
  },
  control: { Control: class { constructor(options) { this.element = options.element; } } },
};

const filter = await import("../../public/features/detections/source-filter.js");
const detections = await import("../../public/features/detections/real-detections.js");

function makeHmi() {
  const status = new Element();
  const layers = {
    normal_bird: new Layer(),
    endangered_mammal: new Layer(),
    normal_bird_truth: new Layer(),
    endangered_mammal_truth: new Layer(),
  };
  const real = new Layer();
  return {
    layers,
    realDetectionLayer: real,
    realDetectionStatus: new Element(),
    detectionSourceStatus: status,
    vocalizationEvents: [
      { sourceType: "simulator", eventId: "sim-1" },
      { sourceType: "simulator", eventId: "sim-2" },
    ],
    basemap: {
      layers: [],
      controls: [],
      fits: [],
      getView() { return { fit: (...args) => this.fits.push(args) }; },
      addLayer(layer) { this.layers.push(layer); },
      addControl(control) { this.controls.push(control); },
    },
  };
}

test("source filter labels keep simulator contract and human-readable names", () => {
  assert.equal(filter.formatDetectionSourceLabel("simulator"), "Simulated");
  assert.equal(filter.formatDetectionSourceLabel("real"), "Real-device");
  for (const missing of [null, undefined, ""]) {
    assert.equal(filter.normalizeDetectionSource(missing), "unknown");
    assert.equal(filter.formatDetectionSourceLabel(missing), "Unknown source");
  }
  assert.equal(filter.formatDetectionSourceLabel("bogus"), "Unknown source");
  assert.equal(filter.normalizeDetectionSource("simulated"), "unknown");
});

test("unknown sourceType is visible under All but hidden under explicit filters", () => {
  // Canonical contract is "simulator" only; the spec spelling "simulated" stays
  // unknown (wrong), yet All is fail-open so such records never vanish silently.
  assert.equal(filter.normalizeDetectionSource("simulated"), "unknown");
  assert.equal(filter.detectionMatchesSourceFilter("bogus", "all"), true);
  assert.equal(filter.detectionMatchesSourceFilter("simulated", "all"), true);
  for (const mode of ["simulator", "real"]) {
    assert.equal(filter.detectionMatchesSourceFilter("bogus", mode), false);
    assert.equal(filter.detectionMatchesSourceFilter("simulated", mode), false);
    for (const missing of [null, undefined, ""]) {
      assert.equal(filter.detectionMatchesSourceFilter(missing, mode), false);
    }
  }
  assert.equal(filter.detectionMatchesSourceFilter("simulator", "simulator"), true);
  assert.equal(filter.detectionMatchesSourceFilter("real", "real"), true);
  assert.equal(filter.detectionMatchesSourceFilter(null, "all"), true);
});

test("each source filter toggles existing layers without recreating them", () => {
  const hmi = makeHmi();
  layersSeed(hmi);

  const first = filter.applyDetectionSourceFilter(hmi, "simulator");
  assert.equal(first.filter, "simulator");
  assert.equal(hmi.layers.normal_bird.visible, true);
  assert.equal(hmi.layers.normal_bird_truth.visible, true);
  assert.equal(hmi.realDetectionLayer.visible, false);
  assert.match(hmi.detectionSourceStatus.textContent, /simulated/i);

  const second = filter.applyDetectionSourceFilter(hmi, "real");
  assert.equal(second.filter, "real");
  assert.equal(hmi.layers.normal_bird.visible, false);
  assert.equal(hmi.layers.normal_bird_truth.visible, false);
  assert.equal(hmi.realDetectionLayer.visible, true);

  filter.applyDetectionSourceFilter(hmi, "all");
  assert.equal(hmi.layers.normal_bird.visible, true);
  assert.equal(hmi.layers.normal_bird_truth.visible, true);
  assert.equal(hmi.realDetectionLayer.visible, true);

  // Repeated filtering reuses the same layer objects.
  assert.equal(hmi.basemap.layers.length, 0);
  assert.equal(Object.keys(hmi.layers).length, 4);
});

function layersSeed(hmi) {
  hmi.layers.normal_bird.getSource().addFeature(new Feature({ sourceType: "simulator" }));
  hmi.layers.normal_bird.getSource().addFeature(new Feature({ sourceType: "simulator" }));
  hmi.realDetectionLayer.getSource().addFeature(new Feature({ sourceType: "real" }));
}

test("repeated filtering does not duplicate markers or invent demo data", () => {
  const hmi = makeHmi();
  layersSeed(hmi);
  for (let i = 0; i < 5; i++) {
    filter.applyDetectionSourceFilter(hmi, "simulator");
    filter.applyDetectionSourceFilter(hmi, "real");
    filter.applyDetectionSourceFilter(hmi, "all");
  }
  assert.equal(hmi.layers.normal_bird.getSource().getFeatures().length, 2);
  assert.equal(hmi.realDetectionLayer.getSource().getFeatures().length, 1);
  assert.doesNotMatch(hmi.detectionSourceStatus.textContent, /demo|sample|hardcoded|fallback/i);
});

test("empty filter results show a clear empty state", () => {
  const hmi = makeHmi();
  hmi.vocalizationEvents = [];
  const result = filter.applyDetectionSourceFilter(hmi, "simulator");
  assert.match(result.message, /No simulated detections/i);
  assert.doesNotMatch(result.message, /demo|sample|Magpie|hardcoded/i);

  const realEmpty = filter.applyDetectionSourceFilter(hmi, "real");
  assert.match(realEmpty.message, /No real-device detections/i);
});

test("loading and backend failure states remain visible while filtering", () => {
  const hmi = makeHmi();
  layersSeed(hmi);
  const loading = filter.applyDetectionSourceFilter(hmi, "all", { loading: true });
  assert.match(loading.message, /Loading detections/i);
  const failed = filter.applyDetectionSourceFilter(hmi, "real", {
    errorMessage: "Unable to load detections. Please try again.",
  });
  assert.match(failed.message, /Unable to load detections/i);
  const ok = filter.applyDetectionSourceFilter(hmi, "all");
  assert.match(ok.message, /detection/i);
});

test("real and simulated marker styles differ by more than colour", () => {
  const realStyle = filter.buildRealDetectionStyle();
  const simStyle = filter.buildSimulatorVocalizationStyle("./icon.png");
  assert.ok(Array.isArray(realStyle) && realStyle.length >= 2);
  assert.ok(Array.isArray(simStyle) && simStyle.length >= 2);
  const realText = realStyle.find((style) => style.options?.text)?.options.text.options.text;
  const simText = simStyle.find((style) => style.options?.text)?.options.text.options.text;
  assert.equal(realText, "REAL");
  assert.equal(simText, "SIM");
  assert.ok(realStyle.some((style) => style.options?.image));
  assert.ok(simStyle.some((style) => style.options?.image));
});

test("real-device filter hides simulated layers while keeping the real layer", () => {
  const hmi = makeHmi();
  layersSeed(hmi);
  hmi.detectionSourceFilter = "real";
  const applied = filter.applyDetectionSourceFilter(hmi, "real");
  assert.equal(hmi.realDetectionLayer.visible, true);
  assert.equal(hmi.layers.normal_bird.visible, false);
  assert.equal(hmi.layers.normal_bird_truth.visible, false);
  assert.match(applied.message, /real-device/i);
  assert.equal(
    filter.buildRealDetectionStyle()[1].options.text.options.text,
    "REAL",
  );
  assert.equal(typeof detections.loadRealDetections, "function");
});

test("species filter state still gates simulated layers under All", () => {
  const hmi = makeHmi();
  layersSeed(hmi);
  hmi.speciesFilterState = ["_normal", "_bird", "normal", "bird"];
  filter.applyDetectionSourceFilter(hmi, "all");
  assert.equal(hmi.layers.normal_bird.visible, true);
  assert.equal(hmi.layers.endangered_mammal.visible, false);
  assert.equal(hmi.layers.normal_bird_truth.visible, true);
  assert.equal(hmi.layers.endangered_mammal_truth.visible, false);
  assert.equal(hmi.realDetectionLayer.visible, true);
});

test("detail labels map contract values to Simulated and Real-device", () => {
  assert.equal(filter.formatDetectionSourceLabel("simulator"), "Simulated");
  assert.equal(filter.formatDetectionSourceLabel("real"), "Real-device");
});

test("truth layers follow production checkbox state (underscore ids)", () => {
  // Production speciesFilterState holds checkbox ids (_normal, _bird, ...),
  // not bare status/type names. Truth layers must follow it like vocalization
  // layers do, or movement markers never render and the toggle looks dead.
  const hmi = makeHmi();
  layersSeed(hmi);
  hmi.speciesFilterState = [
    "_endangered", "_vulnerable", "_near-threatened", "_normal", "_invasive",
    "_mammal", "_bird", "_amphibian", "_reptile", "_insect",
  ];
  filter.applyDetectionSourceFilter(hmi, "simulator");
  assert.equal(hmi.layers.normal_bird_truth.visible, true);
  assert.equal(hmi.layers.normal_bird.visible, true);
  filter.applyDetectionSourceFilter(hmi, "real");
  assert.equal(hmi.layers.normal_bird_truth.visible, false);
  assert.equal(hmi.layers.normal_bird.visible, false);
  filter.applyDetectionSourceFilter(hmi, "all");
  assert.equal(hmi.layers.normal_bird_truth.visible, true);
});

test("/map offers All/Simulated/Real-device as segmented buttons", () => {
  const html = fs.readFileSync(new URL("../../public/pages/map/index.html", import.meta.url), "utf8");
  for (const value of ["all", "simulator", "real"]) {
    assert.match(html, new RegExp(`data-detection-source="${value}"`));
  }
  assert.match(html, /data-detection-source="all"[^>]*aria-pressed="true"/);
  assert.doesNotMatch(html, /<input[^>]*name="detectionSource"/);
  assert.match(html, /id="detection-source-status"/);
});

function vocalizationRecord(sourceType) {
  return {
    _id: `vocal-${sourceType}`, sourceType, species: "Magpie", confidence: 88,
    commonName: "Magpie", type: "Bird", status: "Normal", diet: "Omnivore",
    timestamp: "2026-08-06T10:30:00Z", sensorId: "sim-001",
    microphoneLLA: { latitude: -37.8, longitude: 144.9, altitude: 0 },
    animalEstLLA: { latitude: 10, longitude: 20, altitude: 0 },
    animalTrueLLA: { latitude: 30, longitude: 40, altitude: 0 },
    animalLLAUncertainty: 5,
  };
}

test("unknown-source vocalizations are ingested for All and skipped for explicit filters", async () => {
  const hmiModule = await import("../../public/features/map/hmi-map.js");
  for (const loader of ["updateVocalizationLayerFromLiveData", "updateVocalizationLayerFromPastData"]) {
    const all = makeHmi();
    all.vocalizationEvents = [];
    all.detectionSourceFilter = "all";
    hmiModule[loader](all, [vocalizationRecord("simulated")]);
    assert.equal(all.vocalizationEvents.length, 1, `${loader} keeps unknown sources under All`);

    const sim = makeHmi();
    sim.vocalizationEvents = [];
    sim.detectionSourceFilter = "simulator";
    hmiModule[loader](sim, [vocalizationRecord("simulated")]);
    assert.equal(sim.vocalizationEvents.length, 0, `${loader} skips unknown sources under Simulated`);

    const real = makeHmi();
    real.vocalizationEvents = [];
    real.detectionSourceFilter = "real";
    hmiModule[loader](real, [vocalizationRecord("bogus")]);
    assert.equal(real.vocalizationEvents.length, 0, `${loader} skips unknown sources under Real`);

    const known = makeHmi();
    known.vocalizationEvents = [];
    known.detectionSourceFilter = "all";
    hmiModule[loader](known, [vocalizationRecord("simulator")]);
    assert.equal(known.vocalizationEvents.length, 1, `${loader} still ingests simulator sources`);
  }
});

test("repeated filtering with unknown sources creates no duplicates or demo data", () => {
  const hmi = makeHmi();
  layersSeed(hmi);
  hmi.layers.normal_bird.getSource().addFeature(new Feature({ sourceType: "bogus" }));
  for (let i = 0; i < 5; i++) {
    filter.applyDetectionSourceFilter(hmi, "simulator");
    filter.applyDetectionSourceFilter(hmi, "real");
    filter.applyDetectionSourceFilter(hmi, "all");
  }
  assert.equal(hmi.layers.normal_bird.getSource().getFeatures().length, 3);
  assert.equal(hmi.realDetectionLayer.getSource().getFeatures().length, 1);
  assert.doesNotMatch(hmi.detectionSourceStatus.textContent, /demo|sample|hardcoded|fallback/i);
});

test("switching All→Simulated removes unknown-source markers without adding layers", async () => {
  const hmiModule = await import("../../public/features/map/hmi-map.js");
  const hmi = makeHmi();
  hmi.vocalizationEvents = [];
  hmi.detectionSourceFilter = "all";
  hmi.currentTime = 1750000000;
  const layerKeysBefore = Object.keys(hmi.layers).length;
  const basemapLayersBefore = hmi.basemap.layers.length;
  const basemapControlsBefore = hmi.basemap.controls.length;
  hmiModule.updateVocalizationLayerFromLiveData(hmi, [vocalizationRecord("bogus"), vocalizationRecord("simulated")]);
  assert.equal(hmi.layers.normal_bird.getSource().getFeatures().length, 2);
  const applied = hmiModule.setDetectionSourceFilter(hmi, "simulator");
  for (let i = 0; i < 20; i++) await Promise.resolve();
  assert.equal(applied.filter, "simulator");
  assert.equal(hmi.layers.normal_bird.getSource().getFeatures().length, 0);
  assert.equal(Object.keys(hmi.layers).length, layerKeysBefore);
  assert.equal(hmi.basemap.layers.length, basemapLayersBefore);
  assert.equal(hmi.basemap.controls.length, basemapControlsBefore);
  assert.equal(hmi.vocalizationEvents.length, 2); // cache retained for switching back
  assert.match(hmi.detectionSourceStatus.textContent, /No simulated detections/i);
});

test("Simulated keeps simulator markers and All restores the rest without duplication", async () => {
  const hmiModule = await import("../../public/features/map/hmi-map.js");
  const hmi = makeHmi();
  hmi.vocalizationEvents = [];
  hmi.detectionSourceFilter = "all";
  hmi.currentTime = 1750000000;
  hmiModule.updateVocalizationLayerFromLiveData(hmi, [vocalizationRecord("simulator"), vocalizationRecord("bogus")]);
  const basemapLayersBefore = hmi.basemap.layers.length;
  hmiModule.setDetectionSourceFilter(hmi, "simulator");
  for (let i = 0; i < 20; i++) await Promise.resolve();
  const simFeatures = hmi.layers.normal_bird.getSource().getFeatures();
  assert.equal(simFeatures.length, 1);
  assert.equal(simFeatures[0].get("sourceType"), "simulator");
  hmiModule.setDetectionSourceFilter(hmi, "all");
  for (let i = 0; i < 20; i++) await Promise.resolve();
  assert.equal(hmi.layers.normal_bird.getSource().getFeatures().length, 2);
  assert.equal(hmi.basemap.layers.length, basemapLayersBefore);
  assert.match(hmi.detectionSourceStatus.textContent, /2 detections shown/i);
});

test("movement markers keep a blank source line while detection markers state theirs", () => {
  // Q5A lock-in: only detection markers report Simulated/Real-device; movement
  // markers blank markup_source and are identified as movement elsewhere.
  const source = fs.readFileSync(new URL("../../public/features/map/hmi-map.js", import.meta.url), "utf8");
  assert.match(source, /only detection markers report Simulated\/Real-device/);
  assert.match(source, /if \(values\.isAnimalMovement\) \{\s*\n\s*const sourceEl = document\.getElementById\("markup_source"\);\s*\n\s*if \(sourceEl\) sourceEl\.innerText = "";/);
  assert.match(source, /setDetectionSourceDetail\(values\.sourceType \|\| "unknown"\)/);
});


test("source filtering preserves invalid-coordinate warnings", () => {
  const hmi = makeHmi();

  const warning =
    "No real-device detections displayed. 3 detections skipped due to invalid microphone coordinates.";

  hmi.realDetectionStatus.textContent = warning;

  for (const mode of ["real", "simulator", "all", "real"]) {
    filter.applyDetectionSourceFilter(hmi, mode);

    assert.equal(
      hmi.realDetectionStatus.textContent,
      warning
    );
  }
});

test("source filtering preserves real-device loading and error messages", () => {
  const hmi = makeHmi();

  for (const message of [
    "Loading real-device detections…",
    "Unable to load detections. Please try again.",
  ]) {
    hmi.realDetectionStatus.textContent = message;

    filter.applyDetectionSourceFilter(hmi, "real");

    assert.equal(
      hmi.realDetectionStatus.textContent,
      message
    );
  }
});
