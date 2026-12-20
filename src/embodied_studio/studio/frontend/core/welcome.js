import { ui } from "./i18n.js";

export function showWelcome() {
  const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;
  if (reduced || location.hash || location.search) return;
  try {
    if (sessionStorage.getItem("studio.welcome.seen")) return;
    sessionStorage.setItem("studio.welcome.seen", "1");
  } catch { return; }
  // Script capitals and lowercase letters share a baseline and an exit stroke.
  const letters = {
    H: [62,'M0 -31 C-2 -44 23 -62 27 -53 C30 -45 16 -12 10 6 M11 -17 C23 -13 52 -26 58 -46 C65 -70 48 -55 42 -33 C38 -19 31 5 40 8 Q47 13 62 0'],
    E: [46,'M42 -42 C51 -55 31 -61 21 -48 C11 -37 20 -26 32 -27 C22 -34 3 -23 4 -8 C5 12 27 16 46 0'],
    S: [43,'M40 -43 C50 -63 19 -57 15 -41 C9 -23 39 -23 32 -4 C25 15 3 12 2 0 C1 -7 10 -11 12 -6 M15 10 Q29 13 43 0'],
    e: [33,'M0 0 C16 -2 25 -16 18 -19 C9 -23 -2 -4 4 5 C10 14 24 9 33 0'],
    l: [29,'M0 0 C13 -10 29 -38 26 -50 C23 -64 10 -46 5 -24 C-2 5 7 19 29 0'],
    o: [33,'M0 0 C5 -14 18 -24 23 -16 C29 -7 15 14 7 9 C-2 3 8 -16 20 -17 C18 -9 23 -4 33 0'],
    m: [55,'M0 0 Q10 -15 12 -18 Q16 -18 7 7 C18 -8 24 -20 30 -18 Q35 -17 26 7 C37 -9 44 -20 48 -17 C56 -12 35 11 46 9 Q50 8 55 0'],
    b: [36,'M0 0 C13 -11 28 -38 26 -51 C23 -64 10 -45 5 -22 Q0 -1 4 7 C10 -5 22 -23 28 -16 C34 -8 18 11 9 9 C16 12 28 8 36 0'],
    d: [40,'M0 0 C6 -15 22 -24 24 -16 C17 -19 2 -7 3 4 C5 16 20 6 25 -10 L39 -52 C35 -39 21 -4 25 6 Q29 14 40 0'],
    i: [21,'M0 0 Q6 -9 11 -18 C9 -8 -1 10 9 9 Q15 8 21 0','M15 -29 l0.5 -1'],
    t: [28,'M0 0 Q11 -13 23 -41 C16 -22 0 8 12 9 Q18 10 28 0','M4 -23 Q17 -26 30 -26'],
    u: [39,'M0 0 Q6 -9 10 -18 C6 -5 -5 12 6 9 Q17 8 29 -18 C25 -9 16 11 27 9 Q33 7 39 0']
  };
  function word(value, base, duration, palette) {
    let x = 0;
    let lines = '';
    for (const [index, char] of [...value].entries()) {
      if (char === ' ') { x += 22; continue; }
      const [width, ...strokes] = letters[char];
      const color = palette[Math.floor(index * palette.length / value.length)];
      for (const [n, d] of strokes.entries()) {
        lines += '<path transform="translate('+x+' 0)" d="'+d+'" stroke="'+color+'" pathLength="1" style="animation-delay:'+(base+(index+n*0.79)*duration)+'ms;animation-duration:'+(duration*(n?0.38:1.13))+'ms"/>';
      }
      x += width;
    }
    return '<svg aria-hidden="true" viewBox="-7 -64 '+(x+17)+' 82">'+lines+'</svg>';
  }
  const overlay = document.createElement('studio-welcome');
  const shadow = overlay.attachShadow({mode:'open'});
  shadow.innerHTML = `<style>
    :host{position:fixed;inset:0;z-index:2147483647;display:grid;place-items:center;background:#fcfbfa;color:#414148;opacity:1;transition:opacity .32s ease;font:14px/1.4 -apple-system,BlinkMacSystemFont,'PingFang SC',system-ui,sans-serif}
    :host(.leaving){opacity:0;pointer-events:none}
    h1{margin:0;display:grid;justify-items:center;gap:clamp(8px,1.4vh,16px);width:min(90vw,640px);transform:translateY(-2vh)}
    svg{display:block;overflow:visible;fill:none;stroke-width:4.8;stroke-linecap:round;stroke-linejoin:round}
    svg:first-child{width:min(56vw,330px,54vh)}svg:last-child{width:min(78vw,400px,72vh);stroke-width:3.8}
    path{stroke-dasharray:1;stroke-dashoffset:1;animation:write linear forwards}
    @keyframes write{to{stroke-dashoffset:0}}
    button{position:absolute;right:max(22px,env(safe-area-inset-right));bottom:max(22px,env(safe-area-inset-bottom));border:0;background:transparent;color:#62636b;border-radius:24px;min-height:44px;padding:0 16px;cursor:pointer;font:inherit}
    button:hover{background:#eeedee}button:focus-visible{outline:2px solid #586aa0}
  </style><h1 aria-label="Hello Embodied Studio">` +
    word('Hello',120,220,['#5c8fa1','#678da9','#7988b0','#8e83ad','#a680a2']) +
    word('Embodied Studio',1300,87,['#585764']) + '</h1><button type="button">'+ui('Skip')+' &nbsp;→</button>';
  const previousFocus = document.activeElement;
  const bg = [...document.body.children].filter(e=>e instanceof HTMLElement && !e.inert);
  document.body.append(overlay);
  bg.forEach(e=>e.inert=true);
  const button = shadow.querySelector('button');
  button.focus({preventScroll:true});
  let dismissed = false;
  function finish(){
    if (dismissed) return;
    dismissed=true;
    clearTimeout(timer);
    document.removeEventListener('keydown', onKey);
    overlay.classList.add('leaving');
    setTimeout(()=>{
      overlay.remove();
      bg.forEach(e=>e.inert=false);
      if (previousFocus instanceof HTMLElement && previousFocus.isConnected) previousFocus.focus({preventScroll:true});
    },320);
  }
  function onKey(e){if(e.key==='Escape')finish()}
  document.addEventListener('keydown',onKey);
  button.onclick=finish;
  const timer=setTimeout(finish,3450);
}
