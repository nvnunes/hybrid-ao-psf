window.createHybridEtcView = function createHybridEtcView({root, request, downloadFile, paintMap, paintSource}) {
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
  const spatialHandle = control("spatial-aperture");
  const spectralHandle = control("spectrum-window");
  const sourceHints = etcView.querySelectorAll(".etc-source-hint");
  const spectrumPanel = control("spectrum-panel");
  const spectrumPaths = control("spectrum").querySelectorAll("[data-series]");
  const spectrumLegend = control("spectrum-legend");
  const number = name => control(name).valueAsNumber;
  const sersicModels = new Set(["sersic", "sersic_rotation"]);
  const fieldDescriptions = {
    snr: "Signal to noise per spaxel over the line window",
    signal: "Expected target signal in electrons per spaxel over the line window",
    observation: "Simulated sky-subtracted observation in electrons per spaxel over the line window",
  };
  const spectrumDescriptions = {
    snr: "Signal to noise per channel",
    signal: "Expected target, sky, thermal and dark current electrons per channel",
    observation: "Mock sky-subtracted observation and expected target electrons per channel",
  };
  let fieldView = "snr";
  let spectrumView = "snr";
  let instrument;
  let observation;
  let wavelength;
  let plotWidthMas;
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
      half_light_radius_mas: number("half-light-radius"),
      sersic_index: number("sersic-index"),
      axis_ratio: number("axis-ratio"),
      position_angle_deg: number("position-angle"),
    };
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
    if (sersicModels.has(settings.source)) Object.assign(settings, sersicSettings());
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

  function copyPsf(canvas) {
    const source = byId("full");
    canvas.hidden = source.hidden;
    if (source.hidden) return;
    canvas.width = source.width;
    canvas.height = source.height;
    canvas.getContext("2d").drawImage(source, 0, 0);
  }

  function sourcePreviewKey() {
    return JSON.stringify([observation, scale.value, sersicSettings()]);
  }

  function drawSource() {
    if (!instrument) return;
    const sersic = sersicModels.has(control("source").value);
    const images = lastCalculation?.result.source_previews;
    const hasPreview = sersic && Boolean(images && plotWidthMas);
    const convolved = control("convolved");
    control("source-point").hidden = sersic;
    control("source-preview").hidden = !hasPreview;
    convolved.setAttribute("aria-label", sersic
      ? "Sérsic line emission convolved with the science PSF"
      : "Point source convolved with the science PSF");
    const hint = !sersic || (hasPreview && lastCalculation.previewKey === sourcePreviewKey())
      ? "" : hasPreview ? "Previous preview" : "Calculate to preview";
    for (const label of sourceHints) {
      label.hidden = !hint;
      label.textContent = hint;
    }
    if (!sersic) {
      copyPsf(convolved);
    } else {
      convolved.hidden = !hasPreview;
      if (hasPreview) {
        paintSource("source-preview", images.source, plotWidthMas);
        paintSource("convolved", images.convolved, plotWidthMas);
      }
    }
  }

  function drawPsf(widthMas) {
    if (!instrument) return;
    plotWidthMas = widthMas;
    copyPsf(control("psf"));
    drawSource();
    const source = byId("full");
    for (const axis of etcView.querySelectorAll(".etc-psf-axis")) {
      const sourceAxis = byId("full-axis");
      axis.firstElementChild.textContent = sourceAxis.firstElementChild.textContent;
      axis.lastElementChild.textContent = sourceAxis.lastElementChild.textContent;
      axis.classList.toggle("has-scale", !source.hidden);
    }
  }

  function spectrumScale([minimum, maximum]) {
    if (spectrumView === "signal") {
      const high = maximum > 0 ? Math.ceil(Math.log10(maximum)) : 0;
      const first = minimum > 0 ? Math.floor(Math.log10(minimum)) : -1;
      const low = Math.max(high - 6, Math.min(first, high - 1));
      const ticks = Array.from({length: high - low + 1}, (_, i) => 10 ** (low + i));
      return {transform: Math.log10, low, high, ticks, description: "log scale"};
    }
    if (spectrumView === "observation") {
      const span = maximum - minimum || 1;
      const padding = span * 0.05;
      const ticks = [0];
      if (minimum <= -2 * padding) ticks.unshift(minimum);
      if (maximum >= 2 * padding) ticks.push(maximum);
      return {
        transform: value => value,
        low: minimum - padding,
        high: maximum + padding,
        ticks,
        description: "linear scale",
      };
    }
    const high = maximum;
    return {transform: value => value, low: 0, high: high || 1, ticks: high > 0 ? [0, high] : [0], description: "linear scale"};
  }

  function drawSpectrum(spectrum) {
    const {wavelength_um: wave, snr, aperture_um: window} = spectrum;
    const components = spectrum.signal_electrons;
    const series = {
      snr: {snr},
      signal: components,
      observation: {observation: spectrum.observation_electrons, target: components.target},
    }[spectrumView];
    const start = spectrum.channel_edges_um?.[0] ?? Math.min(wave[0], window[0]);
    const end = spectrum.channel_edges_um?.at(-1) ?? Math.max(wave.at(-1), window[1]);
    const {transform, low, high, ticks, description} = spectrumScale(spectrum.y_limits[spectrumView]);
    const x = value => (value - start) / (end - start);
    const y = value => 1 - (transform(value) - low) / (high - low);
    for (const path of spectrumPaths) {
      const values = series[path.dataset.series];
      path.toggleAttribute("hidden", !values);
      if (!values) continue;
      let continuation = false;
      const line = wave.map((value, i) => {
        const ordinate = y(values[i]);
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
    baseline.toggleAttribute("hidden", spectrumView !== "observation");
    if (spectrumView === "observation") {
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
    unit.textContent = spectrumView === "snr" ? "S/N" : "e⁻";
    unit.title = description;
    control("spectrum").setAttribute("aria-label", `${spectrumDescriptions[spectrumView]} on a ${description} within the spatial aperture, with the extraction channels shaded`);
    spectrumPanel.dataset.view = spectrumView;
    spectrumLegend.hidden = spectrumView === "snr";
    for (const label of spectrumLegend.children) label.hidden = !series[label.dataset.series];
    for (const view of Object.keys(spectrumDescriptions)) {
      control("spectrum-" + view).setAttribute("aria-pressed", String(view === spectrumView));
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

  function drawField(result) {
    const map = result[`${fieldView}_map`];
    const limit = map.peak_snr ?? map.peak_electrons;
    paintMap(map);
    control("map").setAttribute("aria-label", fieldDescriptions[fieldView]);
    control("map-unit").textContent = fieldView === "snr" ? "S/N" : "e⁻";
    control("map-max").textContent = limit.toPrecision(3);
    control("map-min").textContent = spectrumTick(map.min_electrons ?? 0);
    for (const view of Object.keys(fieldDescriptions)) {
      control("field-" + view).setAttribute("aria-pressed", String(view === fieldView));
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
    if (spectralMoved) drawField(result);
    drawSpectrum(result.spectrum);
  }

  window.hybridEtcAperture.bindDrag(spatialHandle, mapOutline, ["x", "y"], activeAperture, moveAperture);
  window.hybridEtcAperture.bindDrag(spectralHandle, control("spectrum"), ["channel"], activeAperture, moveAperture);

  function render(result, aperture) {
    control("result-snr").textContent = result.snr.toPrecision(3);
    control("result-target").textContent = duration(result.target_seconds);
    control("result-total").textContent = duration(result.total_seconds);
    const map = result.snr_map;
    results.style.setProperty("--hv-ifu-aspect", map.width / map.height);
    control("map-x-center").textContent = map.width / 2;
    control("map-x-end").textContent = map.width;
    drawField(result);
    drawAperture(map);
    drawSpectrum(result.spectrum);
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
    const sourceSettings = control("sersic-settings");
    sourceSettings.hidden = sourceSettings.disabled = !sersicModels.has(source);
    const rotationSettings = control("rotation-settings");
    rotationSettings.hidden = rotationSettings.disabled = source !== "sersic_rotation";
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

  form.addEventListener("input", updateForm);
  control("reset").addEventListener("click", () => {
    spatialPlacement = spectralPlacement = null;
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
        lastCalculation = {body, result, aperture, previewKey: sourcePreviewKey()};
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

  for (const view of Object.keys(fieldDescriptions)) {
    control("field-" + view).addEventListener("click", () => {
      fieldView = view;
      if (!results.hidden) drawField(lastCalculation.result);
    });
  }
  for (const view of Object.keys(spectrumDescriptions)) {
    control("spectrum-" + view).addEventListener("click", () => {
      spectrumView = view;
      if (!results.hidden) drawSpectrum(lastCalculation.result.spectrum);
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
