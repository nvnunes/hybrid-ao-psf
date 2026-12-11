window.createHybridEtcView = function createHybridEtcView({root, request, downloadFile, paintMap, paintSource, showScale}) {
  const byId = name => root.querySelector("#hv-" + name);
  const control = name => byId("etc-" + name);
  const tabs = byId("view-tabs");
  const psfTab = byId("psf-tab");
  const etcTab = control("tab");
  const psfView = byId("psf-view");
  const psfSettings = byId("psf-settings");
  const etcView = control("view");
  const form = control("settings");
  const scale = control("scale");
  const disperser = control("disperser");
  const run = control("run");
  const download = control("download");
  const downloadStatus = control("download-status");
  const status = control("status");
  const results = control("results");
  const output = results.parentElement;
  const mapOutline = control("map-outline");
  const plotViewButtons = control("plot-view").querySelectorAll("button");
  const mockStretches = control("mock-stretches");
  const mockStretchButtons = mockStretches.querySelectorAll("button");
  const spatialHandle = control("spatial-aperture");
  const spectralHandle = control("spectrum-window");
  const spectrumWidth = control("spectrum-width");
  const spectrumWidthValue = control("spectrum-width-value");
  const clumpsEnabled = control("clumps-enabled");
  const clumpRows = control("clump-rows");
  const addClump = control("add-clump");
  const sourceHints = etcView.querySelectorAll(".etc-source-hint");
  const sourceHint = control("source-hint");
  const spectrumPanel = control("spectrum-panel");
  const spectrumPaths = control("spectrum").querySelectorAll("[data-series]");
  const spectrumLegend = control("spectrum-legend");
  const targetLegend = spectrumLegend.querySelector('[data-series="target"]');
  const noiseLegend = control("noise-legend");
  const number = name => control(name).valueAsNumber;
  const sersicModels = new Set(["sersic", "sersic_rotation"]);
  const plotDescriptions = {
    snr: {
      field: "Signal to noise per spaxel over the line window",
      spectrum: "Signal to noise per channel",
    },
    signal: {
      field: "Expected target signal in electrons per spaxel over the line window",
      spectrum: "Expected target counts and RMS noise contributions in electrons per channel after sky subtraction",
    },
    observation: {
      field: "Simulated sky-subtracted observation in electrons per spaxel over the line window",
      spectrum: "Mock sky-subtracted observation and expected target electrons per channel",
    },
  };
  let plotView = "snr";
  let mockStretch = "linear";
  let instrument;
  let observation;
  let wavelength;
  let currentBody = null;
  let lastCalculation;
  let pendingBody = null;
  let downloading = false;
  let spatialPlacement;
  let spectralPlacement;

  function selectTab(showEtc) {
    const selected = showEtc ? etcTab : psfTab;
    for (const tab of [psfTab, etcTab]) {
      tab.setAttribute("aria-selected", String(tab === selected));
      tab.tabIndex = tab === selected ? 0 : -1;
    }
    root.dataset.view = showEtc ? "etc" : "psf";
    psfSettings.hidden = psfView.hidden = showEtc;
    etcView.hidden = form.hidden = !showEtc;
    run.hidden = !showEtc;
  }

  function setStatus(message, state = "") {
    if (status.textContent !== message) status.textContent = message;
    status.dataset.state = state;
    results.inert = Boolean(message);
    const calculating = pendingBody !== null && pendingBody === currentBody && state === "loading";
    output.toggleAttribute("data-overlay", Boolean(message) && (!results.hidden || calculating));
  }

  function sersicSettings() {
    return {
      half_light_radius_mas: number("half-light-radius") * 1000,
      sersic_index: number("sersic-index"),
      axis_ratio: number("axis-ratio"),
      position_angle_deg: number("position-angle"),
    };
  }

  function clumpSettings() {
    if (!clumpsEnabled.checked) return [];
    return Array.from(clumpRows.rows, row => {
      const clump = Object.fromEntries(Array.from(row.querySelectorAll("input"),
        input => [input.name, input.valueAsNumber]));
      clump.line_flux *= 1e-17;
      return clump;
    });
  }

  function buildRequestBody() {
    if (!observation || !disperser.value) return null;
    const settings = {
      source: control("source").value,
      scale: scale.value,
      resolving_power: Number(disperser.value),
      line_flux: number("flux") * 1e-17,
      dispersion_kms: number("dispersion"),
      exposure_mode: "frames",
      nodding: control("nodding").value,
      frame_seconds: number("frame"),
      target_frames: number("frames"),
      aperture_width: number("width"),
      aperture_height: number("height"),
      aperture_channels: number("channels"),
    };
    if (sersicModels.has(settings.source)) {
      Object.assign(settings, sersicSettings());
      const clumps = clumpSettings();
      if (clumps.length) settings.clumps = clumps;
    }
    if (settings.source === "sersic_rotation") {
      Object.assign(settings, {
        maximum_velocity_kms: number("rotation-speed"),
        turnover_radius_mas: number("turnover-radius"),
        inclination_deg: number("inclination"),
      });
    }
    return JSON.stringify({...observation, etc: settings});
  }

  function syncRunButton() {
    run.disabled = pendingBody !== null || currentBody === null
      || (currentBody === lastCalculation?.body && !lastCalculation.downloadExpired);
  }

  function applyAperturePlacement(settings) {
    const start = (center, size, length) => Math.min(length - size, Math.max(0, Math.round(center - size / 2)));
    const selected = instrument.scales.find(item => item.id === scale.value);
    const {aperture_width: width, aperture_height: height, aperture_channels: channels} = settings;
    if (spatialPlacement && width <= selected.width && height <= selected.height) {
      settings.aperture_origin = [
        start(spatialPlacement.x, width, selected.width),
        start(spatialPlacement.y, height, selected.height),
      ];
    }
    if (spectralPlacement && channels <= spectralPlacement.totalChannels) {
      settings.aperture_channel_start = start(spectralPlacement.center, channels, spectralPlacement.totalChannels);
    }
  }

  function updateApertureSize() {
    const selected = instrument?.scales.find(item => item.id === scale.value);
    if (results.hidden && selected) {
      results.style.setProperty("--hv-ifu-aspect", selected.width / selected.height);
    }
    const width = number("width");
    const height = number("height");
    const channels = number("channels");
    const band = bandForPower(Number(disperser.value));
    const spatial = selected && width > 0 && height > 0
      ? `${width * selected.spaxel_mas} × ${height * selected.spaxel_mas}` : "—";
    const spectral = band && Number.isInteger(channels) && channels > 0
      ? (channels * band.channel_width_nm).toFixed(2) : "—";
    control("aperture-size").defaultValue = `${spatial} mas · ${spectral} nm`;
  }

  function invalidate() {
    currentBody = buildRequestBody();
    updateApertureSize();
    if (currentBody === lastCalculation?.body) {
      setStatus("");
      const aperture = lastCalculation.aperture;
      if (aperture) {
        const settings = JSON.parse(currentBody).etc;
        applyAperturePlacement(settings);
        const [x, y] = settings.aperture_origin ?? [aperture.center.x, aperture.center.y];
        moveAperture({x, y, channel: settings.aperture_channel_start ?? aperture.center.channel}, false);
      }
    } else if (currentBody !== null && currentBody === pendingBody) {
      setStatus("Calculating exposure", "loading");
    } else if (!observation) {
      setStatus("Waiting for the AO prediction.", "loading");
    } else if (!disperser.value) {
      setStatus("No resolving power covers the line wavelength.");
    } else {
      setStatus(results.hidden ? "" : "Calculate S/N for these settings.");
    }
    syncRunButton();
    drawSource();
  }

  function options(select, choices, label, preferred) {
    const previous = select.value;
    const defaultId = (choices.find(item => item.id === preferred) ?? choices[0]).id;
    select.replaceChildren(...choices.map(item => new Option(label(item), item.id, item.id === defaultId)));
    select.value = choices.some(item => item.id === previous) ? previous : defaultId;
  }

  function bandForPower(power) {
    let selected;
    let bestMargin = -Infinity;
    for (const band of instrument?.dispersers ?? []) {
      if (band.resolving_power !== power) continue;
      const [low, high] = band.wavelength_um;
      const margin = Math.min(wavelength - low, high - wavelength);
      if (margin >= 0 && margin > bestMargin) {
        selected = band;
        bestMargin = margin;
      }
    }
    return selected;
  }

  function updateDispersers() {
    if (!instrument) return;
    const powers = new Set(instrument.dispersers.map(band => band.resolving_power));
    const previous = disperser.value;
    const choices = [...powers].sort((left, right) => left - right).map(power => {
      const option = new Option(`R${power}`, String(power));
      option.disabled = !bandForPower(power);
      return option;
    });
    const defaultOption = choices.find(option => !option.disabled);
    if (defaultOption) defaultOption.defaultSelected = true;
    disperser.replaceChildren(...choices);
    const selected = choices.find(option => option.value === previous && !option.disabled)
      ?? defaultOption;
    disperser.value = selected?.value ?? "";
  }

  function updateScale() {
    const selected = instrument.scales.find(item => item.id === scale.value);
    if (spatialPlacement?.scale !== scale.value) spatialPlacement = null;
    control("width").max = selected.width;
    control("height").max = selected.height;
  }

  function setInstrument(config) {
    instrument = config;
    observation = null;
    spatialPlacement = spectralPlacement = null;
    tabs.hidden = !instrument;
    if (!instrument) {
      selectTab(false);
      psfView.removeAttribute("role");
      psfView.removeAttribute("aria-labelledby");
      invalidate();
      return;
    }
    psfView.setAttribute("role", "tabpanel");
    psfView.setAttribute("aria-labelledby", "hv-psf-tab");
    options(scale, instrument.scales, ({id, spaxel_mas, width, height}) => {
      const sampling = `${spaxel_mas} mas`;
      const label = id === spaxel_mas + "mas" ? sampling : `${id} · ${sampling}`;
      const field = [width, height].map(count => Number((count * spaxel_mas / 1000).toFixed(3)));
      return `${label} · ${field[0]}″×${field[1]}″`;
    }, "50mas");
    updateScale();
    updateDispersers();
    invalidate();
  }

  function setObservation(body, currentWavelength) {
    if (!instrument) return;
    observation = body;
    const changed = wavelength !== currentWavelength;
    wavelength = currentWavelength;
    if (changed) {
      spectralPlacement = null;
      updateDispersers();
    }
    invalidate();
  }

  function sourcePreviewKey() {
    if (control("source").value === "point") {
      return JSON.stringify([observation, scale.value, "point"]);
    }
    const clumps = clumpSettings();
    return JSON.stringify([observation, scale.value, sersicSettings(), clumps, clumps.length ? number("flux") : null]);
  }

  function drawSource() {
    const selected = instrument?.scales.find(item => item.id === scale.value);
    if (!selected) return;
    const fieldWidth = selected.width * selected.spaxel_mas;
    const fieldHeight = selected.height * selected.spaxel_mas;
    etcView.style.setProperty("--hv-source-aspect", selected.width / selected.height);
    showScale("source", fieldWidth / 2);
    showScale("convolved", fieldWidth / 2);

    const sersic = sersicModels.has(control("source").value);
    const images = lastCalculation?.result.source_previews;
    const hasPreview = images?.convolved && Boolean(images.source) === sersic
      && lastCalculation.previewScale === scale.value;
    const convolved = control("convolved");
    control("source-point").hidden = sersic;
    control("source-preview").hidden = !sersic || !hasPreview;
    convolved.setAttribute("aria-label", sersic
      ? "Sérsic line emission convolved with the science PSF"
      : "Point source convolved with the science PSF");
    const hint = hasPreview && lastCalculation.previewKey === sourcePreviewKey()
      ? "" : hasPreview ? "Previous preview" : "Calculate to preview";
    for (const label of sourceHints) {
      label.hidden = !hint || (!sersic && label === sourceHint);
      label.textContent = hint;
    }
    convolved.hidden = !hasPreview;
    if (hasPreview) {
      if (sersic) paintSource("source-preview", images.source, fieldWidth, fieldHeight);
      paintSource("convolved", images.convolved, fieldWidth, fieldHeight);
    }
  }

  function drawPsf() {
    if (!instrument) return;
    const source = byId("full");
    const canvas = control("psf");
    canvas.hidden = source.hidden;
    if (!source.hidden) {
      canvas.width = source.width;
      canvas.height = source.height;
      canvas.getContext("2d").drawImage(source, 0, 0);
    }
    const axis = control("psf-axis");
    const sourceAxis = byId("full-axis");
    axis.firstElementChild.textContent = sourceAxis.firstElementChild.textContent;
    axis.lastElementChild.textContent = sourceAxis.lastElementChild.textContent;
    axis.classList.toggle("has-scale", !source.hidden);
  }

  function spectrumScale([minimum, maximum]) {
    if (plotView === "signal") {
      const high = maximum > 0 ? Math.ceil(Math.log10(maximum)) : 0;
      const first = minimum > 0 ? Math.floor(Math.log10(minimum)) : -1;
      const low = Math.max(high - 6, Math.min(first, high - 1));
      const ticks = Array.from({length: high - low + 1}, (_, i) => 10 ** (low + i));
      return {transform: Math.log10, low, high, ticks, description: "log scale"};
    }
    if (plotView === "observation") {
      const span = maximum - minimum || 1;
      const ticks = [minimum];
      if (minimum <= -0.1 * span && maximum >= 0.1 * span) ticks.push(0);
      if (maximum > minimum) ticks.push(maximum);
      return {
        transform: value => value,
        low: minimum,
        high: maximum > minimum ? maximum : minimum + 1,
        ticks,
        description: "linear scale",
      };
    }
    const high = maximum;
    return {transform: value => value, low: 0, high: high || 1, ticks: high > 0 ? [0, high] : [0], description: "linear scale"};
  }

  function resizeSpectrum(result, aperture) {
    const width = spectrumWidth.valueAsNumber;
    spectrumWidthValue.value = `±${width} FWHM`;
    spectrumWidth.setAttribute("aria-valuetext", spectrumWidthValue.value);
    aperture?.setSpectrumWidth(width);
    drawSpectrum(result.spectrum, aperture);
  }

  function drawSpectrum(spectrum, aperture) {
    const {wavelength_um: wave, snr, aperture_um: window} = spectrum;
    const {first = 0, stop = wave.length} = aperture?.viewport ?? {};
    const visibleWavelengths = wave.slice(first, stop);
    const {target} = spectrum.signal_electrons;
    const series = {
      snr: {snr},
      signal: {target},
      observation: {observation: spectrum.observation_electrons, target},
    }[plotView];
    if (plotView === "signal") {
      for (const [name, noise] of Object.entries(spectrum.noise_electrons)) {
        const line = name === "target" ? "target-noise" : name;
        series[line] = noise;
      }
    }
    const start = spectrum.channel_edges_um?.[first] ?? Math.min(wave[0], window[0]);
    const end = spectrum.channel_edges_um?.[stop] ?? Math.max(wave.at(-1), window[1]);
    const {transform, low, high, ticks, description} = spectrumScale(spectrum.y_limits[plotView]);
    const x = value => (value - start) / (end - start);
    const y = value => 1 - (transform(value) - low) / (high - low);
    for (const path of spectrumPaths) {
      const values = series[path.dataset.series];
      path.toggleAttribute("hidden", !values);
      if (!values) continue;
      let continuation = false;
      const line = visibleWavelengths.map((value, i) => {
        const ordinate = y(values[first + i]);
        if (!Number.isFinite(ordinate)) {
          continuation = false;
          return "";
        }
        const command = continuation ? "L" : "M";
        continuation = true;
        return `${command}${x(value).toFixed(5)} ${ordinate.toFixed(5)}`;
      }).join(" ");
      path.setAttribute("d", line);
    }
    const windowStart = x(window[0]);
    const windowEnd = x(window[1]);
    control("spectrum-window").setAttribute("x", windowStart);
    control("spectrum-window").setAttribute("width", windowEnd - windowStart);
    control("spectrum-window-label").style.left = `${50 * (windowStart + windowEnd)}%`;
    control("spectrum-start").textContent = `${start.toFixed(4)} µm`;
    control("spectrum-end").textContent = `${end.toFixed(4)} µm`;
    const baseline = control("spectrum-baseline");
    baseline.toggleAttribute("hidden", plotView !== "observation");
    if (plotView === "observation") {
      baseline.setAttribute("y1", y(0));
      baseline.setAttribute("y2", y(0));
    }
    const labels = ticks.map((value, index) => {
      const tick = document.createElement("span");
      tick.textContent = spectrumTick(value);
      tick.style.top = `${100 * y(value)}%`;
      tick.toggleAttribute("data-intermediate", value !== 0 && index > 0 && index < ticks.length - 1);
      return tick;
    });
    control("spectrum-y-ticks").replaceChildren(...labels);
    const unit = control("spectrum-unit");
    unit.textContent = plotView === "snr" ? "S/N" : "e⁻";
    unit.title = description;
    control("spectrum").setAttribute("aria-label", `${plotDescriptions[plotView].spectrum} on a ${description} within the spatial aperture, with the extraction channels shaded`);
    spectrumPanel.dataset.view = plotView;
    spectrumLegend.hidden = plotView === "snr";
    targetLegend.textContent = plotView === "observation" ? "Signal" : "Target";
    noiseLegend.hidden = plotView !== "signal";
    for (const label of spectrumLegend.querySelectorAll("[data-series]")) {
      label.hidden = !series[label.dataset.series];
    }
  }

  function spectrumTick(value) {
    if (value === 0) return "0";
    const magnitude = Math.abs(value);
    const text = magnitude >= .01 && magnitude < 1000
      ? String(Number(magnitude.toPrecision(3)))
      : magnitude.toExponential(1).replace("e+", "e");
    return value < 0 ? "−" + text : text;
  }

  function duration(seconds) {
    return seconds < 60 ? seconds.toPrecision(3) + " s" : (seconds / 60).toLocaleString(
      undefined, {maximumFractionDigits: 2}
    ) + " min";
  }

  function drawField(result, aperture) {
    const interactiveMock = plotView === "observation" && aperture;
    const map = interactiveMock ? aperture.mockMap(mockStretch) : result[`${plotView}_map`];
    const limit = map.peak_snr ?? map.peak_electrons;
    paintMap(map);
    control("map").setAttribute("aria-label", plotDescriptions[plotView].field);
    mockStretches.hidden = !interactiveMock;
    control("map-key").title = interactiveMock ? `${mockStretch} stretch in electrons` : "";
    control("map-unit").textContent = plotView === "snr" ? "S/N" : "e⁻";
    control("map-max").textContent = plotView === "signal" ? limit.toPrecision(3) : spectrumTick(limit);
    control("map-min").textContent = spectrumTick(map.min_electrons ?? 0);
    for (const button of mockStretchButtons) {
      button.setAttribute("aria-pressed", String(button.dataset.stretch === mockStretch));
    }
  }

  function drawAperture(map) {
    mapOutline.setAttribute("viewBox", `0 0 ${map.width} ${map.height}`);
    ["x", "y", "width", "height"].forEach((name, index) => spatialHandle.setAttribute(name, map.aperture[index]));
  }

  function activeAperture() {
    return results.hidden || results.inert ? null : lastCalculation?.aperture;
  }

  function moveAperture(position, remember = true) {
    const aperture = activeAperture();
    if (!aperture) return;
    const {spatialMoved, spectralMoved} = aperture.move(position);
    if (!spatialMoved && !spectralMoved) return;
    if (remember && spatialMoved) {
      spatialPlacement = {
        x: aperture.position.x + aperture.width / 2,
        y: aperture.position.y + aperture.height / 2,
        scale: scale.value,
      };
    }
    if (remember && spectralMoved) {
      spectralPlacement = {
        center: aperture.position.channel + aperture.channels / 2,
        totalChannels: aperture.totalChannels,
        power: disperser.value,
      };
    }
    const result = lastCalculation.result;
    control("result-snr").textContent = result.snr.toPrecision(3);
    if (spatialMoved) drawAperture(result.snr_map);
    if (spectralMoved) drawField(result, aperture);
    drawSpectrum(result.spectrum, aperture);
  }

  window.hybridEtcAperture.bindDrag(spatialHandle, mapOutline, ["x", "y"], activeAperture, moveAperture);
  window.hybridEtcAperture.bindDrag(spectralHandle, control("spectrum"), ["channel"], activeAperture, moveAperture);
  spectrumWidth.addEventListener("input", event => {
    event.stopPropagation();
    const aperture = activeAperture();
    if (aperture) resizeSpectrum(lastCalculation.result, aperture);
  });

  function render(result, aperture) {
    control("result-snr").textContent = result.snr.toPrecision(3);
    control("result-target").textContent = duration(result.target_seconds);
    control("result-total").textContent = duration(result.total_seconds);
    const map = result.snr_map;
    results.style.setProperty("--hv-ifu-aspect", map.width / map.height);
    control("map-x-center").textContent = map.width / 2;
    control("map-x-end").textContent = map.width;
    drawField(result, aperture);
    drawAperture(map);
    spectrumWidth.disabled = !aperture;
    if (aperture) spectrumWidth.max = result.spectrum.line.max_half_width_fwhm;
    resizeSpectrum(result, aperture);
    for (const handle of [spatialHandle, spectralHandle]) {
      handle.toggleAttribute("data-draggable", Boolean(aperture));
      if (aperture) handle.setAttribute("tabindex", "0");
      else handle.removeAttribute("tabindex");
    }
    download.disabled = downloading || !result.download_id;
    downloadStatus.textContent = "";
    results.hidden = false;
    setStatus("");
  }

  for (const [name, places] of [["flux", 2], ["dispersion", 1]]) {
    const input = control(name);
    input.addEventListener("blur", () => {
      const value = input.valueAsNumber;
      const display = value.toFixed(places);
      if (Number(display) === value) input.value = display;
    });
  }

  function updateForm() {
    const source = control("source").value;
    const sersic = sersicModels.has(source);
    const sourceSettings = control("sersic-settings");
    sourceSettings.hidden = sourceSettings.disabled = !sersic;
    const rotationSettings = control("rotation-settings");
    rotationSettings.hidden = rotationSettings.disabled = source !== "sersic_rotation";
    control("clumps").hidden = clumpsEnabled.disabled = !sersic;
    const clumpFields = control("clump-fields");
    clumpFields.hidden = clumpFields.disabled = addClump.hidden = !(sersic && clumpsEnabled.checked);
    const inclination = control("inclination");
    inclination.setCustomValidity(inclination.valueAsNumber >= 90 ? "Inclination must be less than 90°." : "");
    if (spectralPlacement?.power !== disperser.value) spectralPlacement = null;
    const nodding = control("nodding").value;
    const targetsPerSequence = [...nodding].filter(frame => frame === "A").length;
    const frames = control("frames");
    frames.min = frames.step = targetsPerSequence;
    frames.setCustomValidity(frames.validity.stepMismatch
      ? `Enter a multiple of ${targetsPerSequence} target frames for ${nodding}.`
      : "");
    updateScale();
    invalidate();
  }

  function appendClump() {
    return clumpRows.appendChild(control("clump-template").content.firstElementChild.cloneNode(true));
  }

  clumpsEnabled.addEventListener("input", () => {
    if (clumpsEnabled.checked && !clumpRows.rows.length) appendClump();
  });
  addClump.addEventListener("click", () => {
    appendClump().querySelector("input").focus();
    invalidate();
  });
  clumpRows.addEventListener("click", event => {
    const button = event.target.closest("button");
    if (!button) return;
    const row = button.closest("tr");
    const next = row.nextElementSibling ?? row.previousElementSibling;
    row.remove();
    (next?.querySelector("button") ?? addClump).focus();
    invalidate();
  });
  form.addEventListener("input", updateForm);
  control("reset").addEventListener("click", () => {
    spatialPlacement = spectralPlacement = null;
    clumpRows.replaceChildren();
    form.reset();
    updateForm();
  });

  form.addEventListener("submit", async event => {
    event.preventDefault();
    if (run.disabled) return;
    const body = currentBody;
    pendingBody = body;
    syncRunButton();
    setStatus("Calculating exposure", "loading");
    try {
      const requestBody = JSON.parse(body);
      requestBody.etc.interactive_aperture = true;
      applyAperturePlacement(requestBody.etc);
      const result = await request("/api/etc", {
        method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(requestBody),
      }, requestBody.etc.source === "sersic_rotation" ? 120000 : 30000);
      if (body === currentBody) {
        const aperture = window.hybridEtcAperture.load(result);
        render(result, aperture);
        lastCalculation = {body, result, aperture, previewKey: sourcePreviewKey(), previewScale: scale.value};
        drawSource();
      }
    } catch (error) {
      if (body === currentBody) setStatus(error.message, "error");
    } finally {
      pendingBody = null;
      syncRunButton();
    }
  });

  download.addEventListener("click", async () => {
    const calculation = lastCalculation;
    const id = calculation?.result.download_id;
    if (results.inert || !id || calculation.downloadExpired || downloading) return;
    const path = "/api/etc/download?" + new URLSearchParams({calculation: id});
    downloading = download.disabled = true;
    downloadStatus.textContent = "";
    try {
      await request(path + "&check=1");
      downloadFile(path);
    } catch (error) {
      if (calculation === lastCalculation) {
        if (error.status === 404) calculation.downloadExpired = true;
        downloadStatus.dataset.state = "error";
        downloadStatus.textContent = error.message;
        syncRunButton();
      }
    } finally {
      downloading = false;
      download.disabled = !lastCalculation?.result.download_id || lastCalculation.downloadExpired;
    }
  });

  for (const button of plotViewButtons) {
    button.addEventListener("click", () => {
      plotView = button.dataset.view;
      for (const option of plotViewButtons) {
        option.setAttribute("aria-pressed", String(option === button));
      }
      if (!results.hidden) {
        drawField(lastCalculation.result, lastCalculation.aperture);
        drawSpectrum(lastCalculation.result.spectrum, lastCalculation.aperture);
      }
    });
  }
  for (const button of mockStretchButtons) {
    button.addEventListener("click", () => {
      mockStretch = button.dataset.stretch;
      if (!results.hidden) drawField(lastCalculation.result, lastCalculation.aperture);
    });
  }

  psfTab.addEventListener("click", () => selectTab(false));
  etcTab.addEventListener("click", () => selectTab(true));
  tabs.addEventListener("keydown", event => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const showEtc = event.key === "End" || (event.key !== "Home" && event.target === psfTab);
    selectTab(showEtc);
    (showEtc ? etcTab : psfTab).focus();
  });

  return {setInstrument, setObservation, drawPsf};
};
