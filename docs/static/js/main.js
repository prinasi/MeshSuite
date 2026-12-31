const $ = selector => document.querySelector(selector);

// Two triangulated ribbons fade into the margins of the title.
function drawMesh() {
  const canvas = $('#mesh');
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const scale = Math.min(devicePixelRatio, 2);
  canvas.width = w * scale;
  canvas.height = h * scale;
  const ctx = canvas.getContext('2d');
  ctx.scale(scale, scale);
  const width = w < 800 ? w * .17 : Math.min(w * .26, (w - 565) / 2);
  for (const side of [1, -1]) {
    ctx.save();
    if (side < 0) {
      ctx.translate(w, 0);
      ctx.scale(-1, 1);
    }
    const fade = ctx.createLinearGradient(0, 0, width, 0);
    fade.addColorStop(0, '#fb572b');
    fade.addColorStop(.5, '#ff7343a0');
    fade.addColorStop(1, '#ff784500');
    ctx.strokeStyle = ctx.fillStyle = fade;
    ctx.lineWidth = .7;
    const point = (i, j) => {
      const u = i / 22, v = j / 15;
      const x = width * (u + .08 * Math.sin(v * 3 + u * 4));
      const y = h * (.37 + .29 * v + .17 * Math.sin(u * 6 - 1.6 + v * 3 + side * .7)
        - .16 * Math.cos(v * 4 - u * 3 + side) + u * .10);
      return [x, y];
    };
    for (let i = -2; i < 24; i++) {
      for (let j = 0; j < 15; j++) {
        const a = point(i,j), b = point(i+1,j), c = point(i,j+1), d = point(i+1,j+1);
        ctx.beginPath();
        ctx.moveTo(...b);
        ctx.lineTo(...a);
        ctx.lineTo(...c);
        ctx.lineTo(...b);
        ctx.globalAlpha = w < 800 ? .19 : .54;
        ctx.stroke();
        ctx.globalAlpha *= .18 + .14 * Math.sin(i * 33 + j * 9);
        ctx.fill();
        if (j === 14) {
          ctx.lineTo(...d);
          ctx.lineTo(...c);
          ctx.stroke();
        }
      }
    }
    ctx.restore();
  }
}
new ResizeObserver(drawMesh).observe($('#mesh'));

const nav = $('nav');
const menu = $('#menu');
function showMenu(open) {
  nav.classList.toggle('open', open);
  menu.setAttribute('aria-expanded', open);
}
menu.onclick = () => showMenu(!nav.classList.contains('open'));
nav.onclick = () => showMenu(false);
function updateNav() {
  const links = [...nav.children];
  const atEnd = window.scrollY + innerHeight >= document.body.scrollHeight - 2;
  const current = atEnd ? links.at(-1) : links.filter(link => $(link.hash).getBoundingClientRect().top <= 110).pop();
  for (const link of links) {
    if (link === current) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  }
}
addEventListener('scroll', updateNav, {passive: true});
updateNav();

const viewer = $('#viewer');
const video = $('#orbit');
const still = $('#still');
const frame = $('#frame');
const ctx = frame.getContext('2d');
const split = $('#split');
const left = $('#left'), right = $('#right');
const seek = $('#seek');

// Each video frame contains three views side by side on a single clock.
function drawFrame() {
  const source = video.readyState >= 2 ? video : still;
  const w = Math.floor((source.videoWidth || source.naturalWidth) / 3);
  const h = source.videoHeight || source.naturalHeight;
  if (!w) return;
  if (frame.width !== w || frame.height !== h) {
    frame.width = w;
    frame.height = h;
  }
  const ratio = frame.clientWidth / frame.clientHeight;
  const visible = viewer.classList.contains('expanded') ? Math.max(w, h * ratio) : Math.min(w, h * ratio);
  const cut = Math.max(0, Math.min(w, Math.round(w / 2 + visible * (split.value / 100 - .5))));
  if (cut) ctx.drawImage(source, w * left.selectedIndex, 0, cut, h, 0, 0, cut, h);
  if (cut < w) ctx.drawImage(source, w * right.selectedIndex + cut, 0, w-cut, h, cut, 0, w-cut, h);
}
still.onload = drawFrame;
new ResizeObserver(drawFrame).observe(frame);
split.oninput = () => {
  $('.divider').style.left = split.value + '%';
  drawFrame();
};
for (const select of [left, right]) {
  select.onchange = () => {
    if (left.value === right.value) {
      const other = select === left ? right : left;
      other.selectedIndex = Number(select.dataset.previous);
    }
    for (const side of [left, right]) side.dataset.previous = side.selectedIndex;
    drawFrame();
  };
  select.dataset.previous = select.selectedIndex;
}

function showTime() {
  const seconds = Math.floor(video.currentTime);
  $('time').textContent = '0:' + String(seconds).padStart(2, '0') + ' / 0:40';
  seek.value = video.currentTime;
  seek.style.setProperty('--progress', video.currentTime / 40 * 100 + '%');
}
let tick;
function animate() {
  drawFrame();
  if (!video.paused) tick = requestAnimationFrame(animate);
}
video.onplaying = () => {
  cancelAnimationFrame(tick);
  animate();
};
video.onloadeddata = video.onseeked = drawFrame;
video.ontimeupdate = showTime;
seek.oninput = () => {
  // A first seek can precede Play, while the video still has preload="none".
  if (video.preload === 'none' && !video.readyState) video.preload = 'auto';
  video.currentTime = Number(seek.value);
  showTime();
};
const play = $('#playback');
video.onplay = video.onpause = () => {
  play.setAttribute('aria-label', video.paused ? 'Play trajectory' : 'Pause trajectory');
  $('#playback use').setAttribute('href', video.paused ? '#play' : '#pause');
};
function playClip(clip) {
  clip.play().catch(error => {
    // Changing scenes or closing the dialog can interrupt a pending play().
    if (error.name !== 'AbortError') throw error;
  });
}
play.onclick = () => video.paused ? playClip(video) : video.pause();

function choose(group, callback) {
  const buttons = document.querySelectorAll(group + ' button');
  buttons.forEach((button, index) => {
    button.onclick = () => {
      for (const item of buttons) item.setAttribute('aria-pressed', item === button);
      callback(index, button);
    };
  });
}
choose('.scenes', (_, button) => {
  const path = 'static/videos/trajectories/' + button.dataset.scene;
  const playing = !video.paused;
  video.pause();
  video.preload = 'none';
  still.src = path + '.jpg';
  video.src = path + '.mp4';
  showTime();
  if (playing) playClip(video);
});
function expand(active) {
  viewer.classList.toggle('expanded', active);
  $('#fullscreen').setAttribute('aria-label', active ? 'Exit expanded view' : 'Expand comparison');
  $('#fullscreen use').setAttribute('href', active ? '#close' : '#expand');
}
$('#fullscreen').onclick = () => expand(!viewer.classList.contains('expanded'));
addEventListener('keydown', event => {
  if (event.key === 'Escape') {
    showMenu(false);
    expand(false);
  }
});

const dialog = $('dialog');
$('#watch').onclick = () => {
  video.pause();
  dialog.showModal();
  playClip($('dialog video'));
};
$('dialog button').onclick = () => dialog.close();
dialog.onclose = () => $('dialog video').pause();

choose('#editing .switch', index => {
  document.querySelectorAll('#editing figure').forEach((panel, i) => {
    panel.hidden = i !== index;
    const clip = panel.querySelector('video');
    if (clip) panel.hidden ? clip.pause() : playClip(clip);
  });
});

let metric = 0;
function updateScores() {
  const id = $('#dataset').value;
  $('#resolution').hidden = id !== 'mip360';
  for (const group of $('#scores').tBodies) group.hidden = group.id !== id;
  const table = document.getElementById(id);
  for (let col = 2; col <= 4; col++) {
    const cells = [...table.querySelectorAll('td[data-values]:nth-child(' + col + ')')];
    for (const cell of cells) cell.textContent = cell.dataset.values.split(' ')[metric];
    const best = (metric === 2 ? Math.min : Math.max)(...cells.map(cell => Number(cell.textContent)));
    for (const cell of cells) cell.classList.toggle('best', Number(cell.textContent) === best);
  }
}
$('#dataset').onchange = updateScores;
choose('#benchmarks .switch', index => {
  metric = index;
  updateScores();
});
updateScores();

$('#copy').onclick = async () => {
  try {
    await navigator.clipboard.writeText($('code').textContent);
    $('#copy').textContent = 'Copied';
  } catch {
    window.getSelection().selectAllChildren($('code'));
    $('#copy').textContent = 'Text selected';
  }
  setTimeout(() => $('#copy').textContent = 'Copy BibTeX', 2000);
};
