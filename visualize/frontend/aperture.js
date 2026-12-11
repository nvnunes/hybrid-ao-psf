(() => {
  const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
  const snr = (signal, variance) => variance > 0 ? signal / Math.sqrt(variance) : 0;

  function decode(values) {
    const bytes = Uint8Array.from(atob(values), character => character.charCodeAt(0));
    return new DataView(bytes.buffer);
  }

  function mapImage(values, image, normalize) {
    const pixels = Uint8Array.from(values, value =>
      Math.round(255 * clamp(normalize(value), 0, 1)));
    return {...image, pixels};
  }

  function signalImage(values, image, maximum) {
    const scale = maximum || 1;
    return mapImage(values, image, value => Math.max(0, value / scale) ** 0.32);
  }

  function load(result) {
    const data = result.aperture_data;
    if (!data) return null;
    const {width: fieldWidth, height: fieldHeight, aperture} = result.snr_map;
    const [x, y, width, height] = aperture;
    const {channels, first_channel: firstChannel, total_channels: totalChannels} = data;
    const {spectrum} = result;
    const samples = spectrum.wavelength_um.length;
    const signal = decode(data.signal);
    const variance = decode(data.variance);
    const observation = decode(data.observation);
    const position = {x, y, channel: data.start_channel};
    const viewport = {first: 0, stop: samples};
    const center = {
      x: Math.ceil((fieldWidth - width) / 2),
      y: Math.floor((fieldHeight - height) / 2),
      channel: data.centered_channel,
    };
    const sample = (cube, pixel, channel) => cube.getFloat64(8 * (pixel * samples + channel), true);

    function setSpectrumWidth(width) {
      const line = spectrum.line;
      const edges = spectrum.channel_edges_um;
      let first = Math.min(position.channel, center.channel) - firstChannel;
      let stop = Math.max(position.channel, center.channel) - firstChannel + channels;
      for (const component of [line, ...(line.clumps ?? [])]) {
        const halfWidth = width * component.fwhm_um + component.rotation_margin_um;
        while (first > 0 && edges[first] > component.center_um - halfWidth) first--;
        while (stop < samples && edges[stop] < component.center_um + halfWidth) stop++;
      }
      Object.assign(viewport, {first, stop});
    }

    function updateMaps(first, stop) {
      const pixels = fieldWidth * fieldHeight;
      const counts = new Float64Array(pixels);
      const noiseRatio = new Float64Array(pixels);
      for (let pixel = 0; pixel < pixels; pixel++) {
        let varianceSum = 0;
        for (let channel = first; channel < stop; channel++) {
          counts[pixel] += sample(signal, pixel, channel);
          varianceSum += sample(variance, pixel, channel);
        }
        noiseRatio[pixel] = snr(counts[pixel], varianceSum);
      }
      result.signal_map = signalImage(counts, result.signal_map, result.signal_map.peak_electrons);
      result.snr_map = signalImage(noiseRatio, result.snr_map, result.snr_map.peak_snr);
    }

    function mockMap(stretch) {
      const first = position.channel - firstChannel;
      const stop = first + channels;
      const realization = new Float64Array(fieldWidth * fieldHeight);
      for (let pixel = 0; pixel < realization.length; pixel++) {
        for (let channel = first; channel < stop; channel++) {
          realization[pixel] += sample(observation, pixel, channel);
        }
      }
      const map = result.observation_map;
      const {min_electrons: minimum, peak_electrons: maximum} = map;
      if (stretch === "asinh") {
        const scale = map.asinh_scale_electrons ?? (-minimum || 1);
        const low = Math.asinh(minimum / scale);
        const span = Math.asinh(maximum / scale) - low || 1;
        return mapImage(realization, map, value => (Math.asinh(value / scale) - low) / span);
      }
      const span = maximum - minimum || 1;
      const linear = value => (value - minimum) / span;
      const normalize = stretch === "sqrt" ? value => Math.sqrt(Math.max(0, linear(value))) : linear;
      return mapImage(realization, map, normalize);
    }

    function updateSpectrum(first, stop) {
      const target = new Float64Array(samples);
      const variances = new Float64Array(samples);
      const extracted = new Float64Array(samples);
      for (let row = position.y; row < position.y + height; row++) {
        for (let col = position.x; col < position.x + width; col++) {
          const pixel = row * fieldWidth + col;
          for (let channel = 0; channel < samples; channel++) {
            target[channel] += sample(signal, pixel, channel);
            variances[channel] += sample(variance, pixel, channel);
            extracted[channel] += sample(observation, pixel, channel);
          }
        }
      }
      spectrum.snr = Array.from(target, (value, channel) => snr(value, variances[channel]));
      spectrum.signal_electrons.target = Array.from(target);
      // With nodding, target shot variance equals target counts and the backgrounds
      // stay uniform across the IFU for fixed aperture dimensions.
      spectrum.noise_electrons.target = Array.from(target, value => Math.sqrt(Math.max(0, value)));
      spectrum.observation_electrons = Array.from(extracted);
      spectrum.aperture_um = [spectrum.channel_edges_um[first], spectrum.channel_edges_um[stop]];
      let lineSignal = 0;
      let lineVariance = 0;
      for (let channel = first; channel < stop; channel++) {
        lineSignal += target[channel];
        lineVariance += variances[channel];
      }
      result.snr = snr(lineSignal, lineVariance);
    }

    function move(next) {
      const x = clamp(next.x ?? position.x, 0, fieldWidth - width);
      const y = clamp(next.y ?? position.y, 0, fieldHeight - height);
      const channel = clamp(next.channel ?? position.channel,
        firstChannel + viewport.first, firstChannel + viewport.stop - channels);
      const spatialMoved = x !== position.x || y !== position.y;
      const spectralMoved = channel !== position.channel;
      if (!spatialMoved && !spectralMoved) return {};
      Object.assign(position, {x, y, channel});
      const first = channel - firstChannel;
      const stop = first + channels;
      if (spectralMoved) updateMaps(first, stop);
      updateSpectrum(first, stop);
      result.snr_map.aperture = [x, y, width, height];
      return {spatialMoved, spectralMoved};
    }

    return {position, center, width, height, fieldWidth, fieldHeight, channels, totalChannels, viewport, setSpectrumWidth, move, mockMap};
  }

  function bindDrag(handle, plot, axes, getAperture, move) {
    let drag;
    const spatial = axes.length === 2;
    handle.addEventListener("pointerdown", event => {
      const aperture = getAperture();
      if (event.button !== 0 || drag || !aperture) return;
      event.preventDefault();
      const bounds = plot.getBoundingClientRect();
      const scaleX = (spatial ? aperture.fieldWidth : aperture.viewport.stop - aperture.viewport.first) / bounds.width;
      const scaleY = aperture.fieldHeight / bounds.height;
      drag = {id: event.pointerId, aperture, start: {...aperture.position}, x: event.clientX, y: event.clientY, scaleX, scaleY};
      handle.setPointerCapture(event.pointerId);
      handle.toggleAttribute("data-dragging", true);
    });
    handle.addEventListener("pointermove", event => {
      if (event.pointerId !== drag?.id || getAperture() !== drag.aperture) return;
      const dx = (event.clientX - drag.x) * drag.scaleX;
      const dy = (event.clientY - drag.y) * drag.scaleY;
      move(spatial
        ? {x: Math.round(drag.start.x + dx), y: Math.round(drag.start.y + dy)}
        : {channel: Math.round(drag.start.channel + dx)});
    });
    handle.addEventListener("lostpointercapture", () => {
      drag = null;
      handle.removeAttribute("data-dragging");
    });
    function recenter(aperture) {
      move(Object.fromEntries(axes.map(axis => [axis, aperture.center[axis]])));
    }
    handle.addEventListener("dblclick", () => {
      const aperture = getAperture();
      if (aperture) recenter(aperture);
    });
    handle.addEventListener("keydown", event => {
      const aperture = getAperture();
      if (!aperture) return;
      if (event.key === "Home") {
        event.preventDefault();
        recenter(aperture);
        return;
      }
      const delta = {ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [1, -1], ArrowDown: [1, 1]}[event.key];
      if (!delta || !axes[delta[0]]) return;
      const axis = axes[delta[0]];
      event.preventDefault();
      move({[axis]: aperture.position[axis] + delta[1]});
    });
  }

  window.hybridEtcAperture = {load, bindDrag};
})();
