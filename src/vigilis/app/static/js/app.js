(() => {
    const fileInput = document.getElementById('file-input');
    const uploadText = document.getElementById('upload-text');
    const uploadSub = document.getElementById('upload-sub');
    const dropZone = document.getElementById('drop-zone');
    const clearFileBtn = document.getElementById('clear-file-btn');
    const uploadForm = document.getElementById('upload-form');
    const statusStepper = document.getElementById('status-stepper');

    if (fileInput && uploadText && uploadSub && dropZone) {
        const defaultUploadText = uploadText.textContent;
        const defaultUploadSub = uploadSub.textContent;

        const applySelectedFile = (file) => {
            if (!file) return;
            uploadText.textContent = file.name;
            uploadSub.textContent = 'Ready to Process';
            dropZone.classList.add('is-ready');
            if (clearFileBtn) clearFileBtn.classList.remove('is-hidden');
        };

        const resetSelectedFile = () => {
            const wasClearFocused = document.activeElement === clearFileBtn;
            fileInput.value = '';
            uploadText.textContent = defaultUploadText;
            uploadSub.textContent = defaultUploadSub;
            dropZone.classList.remove('is-ready');
            if (clearFileBtn) clearFileBtn.classList.add('is-hidden');
            if (wasClearFocused) fileInput.focus();
        };

        if (clearFileBtn) {
            clearFileBtn.addEventListener('click', resetSelectedFile);
        }

        fileInput.addEventListener('change', function () {
            if (this.files && this.files[0]) {
                applySelectedFile(this.files[0]);
            } else {
                resetSelectedFile();
            }
        });

        ['dragenter', 'dragover'].forEach((evt) => {
            dropZone.addEventListener(evt, (e) => {
                e.preventDefault();
                dropZone.classList.add('dragover');
            });
        });

        ['dragleave', 'dragend'].forEach((evt) => {
            dropZone.addEventListener(evt, () => {
                dropZone.classList.remove('dragover');
            });
        });

        dropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropZone.classList.remove('dragover');
            const files = e.dataTransfer && e.dataTransfer.files;
            if (files && files[0]) {
                try {
                    const dt = new DataTransfer();
                    dt.items.add(files[0]);
                    fileInput.files = dt.files;
                } catch (_) {
                    // Fallback if DataTransfer assignment is unsupported
                }
                if (fileInput.files && fileInput.files.length > 0) {
                    applySelectedFile(fileInput.files[0]);
                } else {
                    resetSelectedFile();
                }
            }
        });
    }

    const interactiveEls = document.querySelectorAll('.has-halftone');
    interactiveEls.forEach((el) => {
        el.addEventListener('pointermove', (e) => {
            const rect = el.getBoundingClientRect();
            el.style.setProperty('--btn-x', `${e.clientX - rect.left}px`);
            el.style.setProperty('--btn-y', `${e.clientY - rect.top}px`);
        });

        el.addEventListener('pointerleave', () => {
            el.style.setProperty('--btn-x', '-9999px');
            el.style.setProperty('--btn-y', '-9999px');
        });

        el.addEventListener('pointerdown', (e) => {
            const rect = el.getBoundingClientRect();
            el.style.setProperty('--ripple-x', `${e.clientX - rect.left}px`);
            el.style.setProperty('--ripple-y', `${e.clientY - rect.top}px`);
            el.classList.remove('is-rippling');
            void el.offsetWidth;
            el.classList.add('is-rippling');
        });

        el.addEventListener('animationend', (e) => {
            if (e.animationName === 'halftone-ripple') {
                el.classList.remove('is-rippling');
            }
        });
    });

    // WebGL2 Gemini FBM Turbulence Dot-Matrix Shader (1:1 from aventar)
    const geminiHalftoneController = (() => {
        const container = document.querySelector('.canvas-halftone');
        const canvas = document.getElementById('gemini-halftone-canvas');
        if (!container || !canvas) return { setActive: () => {} };

        const gl = canvas.getContext('webgl2', {
            alpha: true,
            antialias: false,
            depth: false,
            stencil: false,
            powerPreference: 'low-power'
        });
        if (!gl) return { setActive: () => {} };

        const vsSource = `#version 300 es
            in vec2 a_pos;
            void main() {
                gl_Position = vec4(a_pos, 0.0, 1.0);
            }
        `;

        const fsSource = `#version 300 es
            precision highp float;

            uniform vec2 u_res;
            uniform float u_time;
            uniform float u_cell;
            uniform float u_presence;
            out vec4 outColor;

            float hash21(vec2 p) {
                p = fract(p * vec2(123.34, 456.21));
                p += dot(p, p + 45.32);
                return fract(p.x * p.y);
            }

            float noise(vec2 p) {
                vec2 i = floor(p);
                vec2 f = fract(p);
                vec2 u = f * f * (3.0 - 2.0 * f);
                float a = hash21(i);
                float b = hash21(i + vec2(1.0, 0.0));
                float c = hash21(i + vec2(0.0, 1.0));
                float d = hash21(i + vec2(1.0, 1.0));
                return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
            }

            // Smooth 2-octave fluid noise (liquid swells, no high-frequency smoke)
            float fluidNoise(vec2 p) {
                float v = 0.65 * noise(p);
                v += 0.35 * noise(p * 1.85 + vec2(11.3, 7.1));
                return v;
            }

            vec3 geminiPalette(float t) {
                vec3 cBlue   = vec3(0.259, 0.522, 0.957); // #4285F4
                vec3 cCyan   = vec3(0.325, 0.765, 0.965); // #53C3F6
                vec3 cViolet = vec3(0.608, 0.447, 0.796); // #9B72CB
                vec3 cCoral  = vec3(0.851, 0.396, 0.439); // #D96570
                vec3 cAmber  = vec3(0.949, 0.659, 0.475); // #F2A879

                float x = fract(t) * 5.0;
                if (x < 1.0) return mix(cBlue, cViolet, smoothstep(0.0, 1.0, x));
                if (x < 2.0) return mix(cViolet, cCoral, smoothstep(0.0, 1.0, x - 1.0));
                if (x < 3.0) return mix(cCoral, cAmber, smoothstep(0.0, 1.0, x - 2.0));
                if (x < 4.0) return mix(cAmber, cCyan, smoothstep(0.0, 1.0, x - 3.0));
                return mix(cCyan, cBlue, smoothstep(0.0, 1.0, x - 4.0));
            }

            void main() {
                // Quantize sampling to the 2.5px dot-matrix cell center
                vec2 cellIdx = floor(gl_FragCoord.xy / u_cell);
                vec2 cellCenter = (cellIdx + 0.5) * u_cell;
                vec2 uv = cellCenter / u_res;
                float aspect = u_res.x / max(u_res.y, 1.0);

                // Smooth liquid water-wave flow matching stepper tempo
                float t = u_time * 0.48;
                float x = uv.x * aspect;
                float flow = t * 0.34 + 0.10 * sin(t * 0.65);

                // Coherent travelling water swells (3 overlapping sine waves + gentle fluid warp)
                float warp = fluidNoise(vec2(x * 0.65 - flow * 0.6, t * 0.18));
                float swell1 = 0.5 + 0.5 * sin(x * 2.4 - flow * 2.2 + warp * 1.4);
                float swell2 = 0.5 + 0.5 * sin(x * 3.9 - flow * 3.1 + 1.7 - warp * 1.1);
                float swell3 = 0.5 + 0.5 * sin(x * 1.5 + flow * 1.1 + 3.1);
                float waterCrest = 0.48 * swell1 + 0.32 * swell2 + 0.20 * swell3;

                // Recedes smoothly upward as u_presence eases 1.0 -> 0.0
                float presence = smoothstep(0.0, 1.0, u_presence);
                float edgeTaper = smoothstep(0.0, 0.14, uv.x) * smoothstep(1.0, 0.86, uv.x);
                float waveHeight = 2.0 * (0.14 + 0.22 * waterCrest + 0.05 * warp) * mix(0.65, 1.0, edgeTaper) * mix(0.25, 1.0, presence);
                float topDist = 1.0 - uv.y;
                float topMask = 1.0 - smoothstep(0.0, max(waveHeight, 0.001), topDist);
                topMask = pow(topMask, 1.75) * mix(0.45, 1.0, edgeTaper);

                // Continuous water body with subtle caustic shimmer (no smoky holes)
                float caustic = fluidNoise(vec2(x * 1.35 - flow * 0.9, topDist * 3.2 - t * 0.28));
                float shimmer = 0.80 + 0.24 * smoothstep(0.25, 0.85, caustic);
                float intensity = clamp(topMask * shimmer * presence, 0.0, 1.0);

                // Soft anti-aliased halftone dot circle inside the cell
                vec2 local = (gl_FragCoord.xy - cellCenter) / (0.5 * u_cell);
                float dist = length(local);
                float dotRadius = sqrt(intensity) * 0.90;
                float dotAlpha = 1.0 - smoothstep(dotRadius - 0.28, dotRadius + 0.18, dist);

                // Flowing Gemini colors carried smoothly along the water swells
                float colorPhase = uv.x * 0.82 - t * 0.18 + 0.18 * swell1 + 0.12 * caustic;
                vec3 col = geminiPalette(colorPhase);
                col = mix(col, vec3(1.0), 0.12 * smoothstep(0.65, 1.0, intensity));

                float alpha = dotAlpha * smoothstep(0.0, 0.58, intensity) * presence;
                outColor = vec4(col * alpha, alpha);
            }
        `;

        const compileShader = (type, src) => {
            const shader = gl.createShader(type);
            gl.shaderSource(shader, src);
            gl.compileShader(shader);
            if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
                gl.deleteShader(shader);
                return null;
            }
            return shader;
        };

        const vs = compileShader(gl.VERTEX_SHADER, vsSource);
        const fs = compileShader(gl.FRAGMENT_SHADER, fsSource);
        if (!vs || !fs) return { setActive: () => {} };

        const program = gl.createProgram();
        gl.attachShader(program, vs);
        gl.attachShader(program, fs);
        gl.linkProgram(program);
        if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
            gl.deleteProgram(program);
            return { setActive: () => {} };
        }

        const posLoc = gl.getAttribLocation(program, 'a_pos');
        const resLoc = gl.getUniformLocation(program, 'u_res');
        const timeLoc = gl.getUniformLocation(program, 'u_time');
        const cellLoc = gl.getUniformLocation(program, 'u_cell');
        const presenceLoc = gl.getUniformLocation(program, 'u_presence');

        const buf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, buf);
        gl.bufferData(
            gl.ARRAY_BUFFER,
            new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]),
            gl.STATIC_DRAW
        );

        let dpr = Math.min(window.devicePixelRatio || 1, 2);
        const resize = () => {
            dpr = Math.min(window.devicePixelRatio || 1, 2);
            const w = Math.max(1, Math.floor(container.clientWidth * dpr));
            const h = Math.max(1, Math.floor(container.clientHeight * dpr));
            if (canvas.width !== w || canvas.height !== h) {
                canvas.width = w;
                canvas.height = h;
                gl.viewport(0, 0, w, h);
            }
        };
        window.addEventListener('resize', resize, { passive: true });
        resize();

        const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
        let rafId = null;
        let active = false;
        let startTs = 0;
        let lastTs = 0;
        let presence = 0;

        const drawFrame = (ts) => {
            if (!startTs) startTs = ts;
            const dt = lastTs ? Math.min((ts - lastTs) * 0.001, 0.05) : 0.016;
            lastTs = ts;
            if (active) {
                presence = Math.min(1, presence + dt / 0.55);
            } else {
                presence = Math.max(0, presence - dt / 0.95);
            }
            const elapsed = reducedMotion.matches ? 1.5 : (ts - startTs) * 0.001;
            resize();
            gl.clearColor(0, 0, 0, 0);
            gl.clear(gl.COLOR_BUFFER_BIT);
            gl.useProgram(program);
            gl.bindBuffer(gl.ARRAY_BUFFER, buf);
            gl.enableVertexAttribArray(posLoc);
            gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 0, 0);
            gl.uniform2f(resLoc, canvas.width, canvas.height);
            gl.uniform1f(timeLoc, elapsed);
            gl.uniform1f(cellLoc, 2.5 * dpr);
            gl.uniform1f(presenceLoc, presence);
            gl.drawArrays(gl.TRIANGLES, 0, 6);
        };

        const tick = (ts) => {
            if (document.hidden || reducedMotion.matches) {
                rafId = null;
                return;
            }
            drawFrame(ts);
            if (active || presence > 0.001) {
                rafId = requestAnimationFrame(tick);
            } else {
                rafId = null;
                lastTs = 0;
            }
        };

        const startLoop = () => {
            if (reducedMotion.matches) {
                presence = active ? 1 : 0;
                drawFrame(performance.now());
                return;
            }
            if (!rafId && !document.hidden) {
                lastTs = performance.now();
                rafId = requestAnimationFrame(tick);
            }
        };

        document.addEventListener('visibilitychange', () => {
            if (document.hidden && rafId) {
                cancelAnimationFrame(rafId);
                rafId = null;
            } else if (!document.hidden && (active || presence > 0.001)) {
                startLoop();
            }
        });

        return {
            setActive: (nextActive) => {
                active = nextActive;
                if (active) {
                    if (presence <= 0.001) startTs = 0;
                    startLoop();
                } else if (!reducedMotion.matches && presence > 0.001) {
                    startLoop();
                }
            }
        };
    })();

    const siteHeader = document.querySelector('header');
    if (siteHeader && typeof ResizeObserver !== 'undefined') {
        const updateHeaderClearance = () => {
            const h = Math.ceil(siteHeader.getBoundingClientRect().height);
            if (h > 0) {
                document.documentElement.style.setProperty('--header-clearance', `${h + 16}px`);
            }
        };
        const headerObserver = new ResizeObserver(updateHeaderClearance);
        headerObserver.observe(siteHeader);
        updateHeaderClearance();
    }

    if (uploadForm && statusStepper) {
        const statusTimer = document.getElementById('upload-status-timer');
        const submitBtn = uploadForm.querySelector('button[type="submit"]');
        let timerId = null;
        let submitting = false;

        uploadForm.addEventListener('submit', (e) => {
            if (submitting) {
                e.preventDefault();
                return;
            }
            submitting = true;
            uploadForm.setAttribute('aria-busy', 'true');
            if (submitBtn) submitBtn.disabled = true;
            if (clearFileBtn) clearFileBtn.disabled = true;

            statusStepper.classList.remove('is-hidden');
            geminiHalftoneController.setActive(true);
            if (statusTimer) {
                const start = performance.now();
                statusTimer.textContent = '0.0s';
                if (timerId) clearInterval(timerId);
                timerId = setInterval(() => {
                    statusTimer.textContent = `${((performance.now() - start) / 1000).toFixed(1)}s`;
                }, 100);
            }
        });

        window.addEventListener('pageshow', () => {
            submitting = false;
            uploadForm.removeAttribute('aria-busy');
            if (submitBtn) submitBtn.disabled = false;
            if (clearFileBtn) clearFileBtn.disabled = false;

            if (timerId) {
                clearInterval(timerId);
                timerId = null;
            }
            statusStepper.classList.add('is-hidden');
            geminiHalftoneController.setActive(false);
        });
    }
})();
