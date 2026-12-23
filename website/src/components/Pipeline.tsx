import React from 'react';

// Project room coordinates onto the two floor axes. Heights stay vertical.
const point = (x: number, y: number, z = 0) => `${270 + (x - y) * 1.1},${112 + (x + y) * 0.55 - z}`;
const paper = 'var(--bg)';
const cream = 'var(--surface)';
const wood = 'var(--accent-ochre)';
const rust = 'var(--accent-orange)';
const wine = 'var(--accent-burgundy)';
const tint = (color: string, percent: number, base = paper) =>
  `color-mix(in srgb, ${color} ${percent}%, ${base})`;
const line = tint(wine, 60, wood);

function box(x: number, y: number, z: number, w: number, d: number, h: number, color = cream) {
  const a = point(x, y, z + h);
  const b = point(x + w, y, z + h);
  const c = point(x + w, y + d, z + h);
  const e = point(x, y + d, z + h);
  const base = point(x + w, y + d, z);
  return (
    <g>
      <polygon points={`${e} ${c} ${base} ${point(x, y + d, z)}`} fill={tint(wine, 16, color)} />
      <polygon points={`${b} ${c} ${base} ${point(x + w, y, z)}`} fill={tint(wood, 11, color)} />
      <polygon points={`${a} ${b} ${c} ${e}`} fill={color} />
    </g>
  );
}

function Plant({x, y, scale = 1}: {x: number; y: number; scale?: number}) {
  return (
    <g transform={`translate(${point(x, y)}) scale(${scale})`}>
      <path d="M-12 -22L-9 0Q0 6 9 0L12 -22Z" fill={tint(rust, 45)} />
      <ellipse cy="-22" rx="12" ry="4" fill={line} />
      {[-66, -41, -21, 7, 37, 61].map((angle, i) => (
        <g
          key={angle}
          transform={`translate(0 -22) rotate(${angle}) scale(1 ${1.2 - Math.abs(angle) / 135})`}
        >
          <path d="M0 0Q-16 -23 0 -49Q16 -18 0 0" fill={i % 2 ? wood : tint(rust, 55)} />
          <path d="M0 0V-38" />
        </g>
      ))}
    </g>
  );
}

function Room() {
  const plank = tint(wood, 10);
  return (
    <g stroke={line} strokeWidth=".95" strokeLinejoin="round">
      {box(0, 0, -10, 222, 222, 10, plank)}
      <g strokeWidth=".55" opacity=".47">
        {Array.from({length: 21}, (_, i) => (
          <path
            key={i}
            d={`M${point(i * 10 + 10, 0)}L${point(i * 10 + 10, 222)}
            M${point(0, i * 10 + 10)}L${point(222, i * 10 + 10)}`}
          />
        ))}
      </g>
      {box(0, 0, 0, 7, 222, 96)}
      {box(7, 0, 0, 88, 7, 96)}
      {box(95, 0, 80, 48, 7, 16)}
      {box(143, 0, 0, 79, 7, 96)}
      {box(7, 7, 0, 2, 215, 5)}
      {box(7, 7, 0, 88, 2, 5)}
      {box(143, 7, 0, 79, 2, 5)}
      {/* Recessed windows and sill */}
      {box(7, 92, 34, 2, 106, 52, paper)}
      {[0, 1, 2, 3].map((i) => (
        <g key={i}>{box(9, 94 + 26 * i, 36, 1, 24, 48, tint(wood, 6))}</g>
      ))}
      {box(10, 92, 67, 1, 106, 2)}
      {box(8, 89, 31, 7, 112, 3)}
      {box(8, 32, 39, 2, 35, 42, wood)}
      {box(10, 34, 41, 1, 31, 38, paper)}
      <g transform="matrix(-1.1 .55 0 1 243 77)">
        <circle cx="18" cy="-4" r="8" fill={rust} stroke="none" />
        <path d="M1 17L9 4L15 10L21 5L27 17Z" fill={wood} stroke="none" />
      </g>
      {/* Storage with books */}
      {box(31, 9, 0, 60, 20, 30, tint(wood, 38))}
      {[32, 52, 72].map((x) => (
        <g key={x}>{box(x, 29, 2, 18, 1, 26, plank)}</g>
      ))}
      {box(29, 8, 30, 64, 23, 3, plank)}
      {[18, 21, 15, 16, 19, 14].map((h, i) => (
        <g key={i}>{box(36 + i * 4, 13, 33, 4, 11, h, [wine, cream, rust, wood][i % 4])}</g>
      ))}
      {box(68, 13, 33, 17, 11, 3, wine)}
      {box(69, 12, 36, 16, 11, 3, cream)}
      {box(156, 7, 35, 50, 2, 45, wood)}
      {box(158, 9, 37, 46, 1, 41, paper)}
      <g transform="matrix(1.1 .55 0 1 437 148)" stroke="none">
        <circle cx="27" cy="-7" r="9" fill={wood} />
        <path d="M0 12Q8 -11 23 3L38 8V13H0Z" fill={rust} />
        <path d="M10 13Q30 -4 38 3V13Z" fill={wine} />
      </g>
      <Plant x={32} y={57} />
      {/* Woven rug, couch and low table */}
      {box(41, 76, 0, 90, 103, 1, tint(rust, 18))}
      {box(45, 80, 1, 82, 95, 0, plank)}
      {box(48, 83, 1, 76, 89, 0, tint(wood, 22))}
      {box(16, 87, 1, 43, 89, 12, tint(rust, 65))}
      {[0, 1].map((i) => (
        <g key={i}>
          {box(14, 86 + i * 45, 12, 12, 44, 31, tint(rust, 48))}
          {box(26, 91 + i * 39, 13, 34, 38, 10, tint(rust, 32))}
        </g>
      ))}
      {box(15, 83, 9, 46, 9, 22, tint(rust, 50))}
      {box(15, 169, 9, 46, 9, 22, tint(rust, 50))}
      {[85, 106].flatMap((x) =>
        [106, 151].map((y) => <g key={x + y}>{box(x, y, 1, 3, 3, 16, line)}</g>),
      )}
      {box(82, 103, 17, 30, 54, 4, tint(wood, 48))}
      {box(90, 129, 21, 14, 18, 2, wine)}
      {box(91, 128, 23, 14, 18, 2, paper)}
      <g transform={`translate(${point(97, 116, 22)})`}>
        <path d="M-4 -9V0Q0 4 4 0V-9" fill={paper} />
        <ellipse cy="-9" rx="4" ry="2" fill={wine} />
      </g>
      <Plant x={31} y={204} scale={0.76} />
      {box(0, 215, 0, 68, 7, 28)}
      {box(215, 7, 0, 7, 82, 39)}
      {box(215, 163, 0, 7, 59, 27)}
      {box(175, 215, 0, 40, 7, 27)}
    </g>
  );
}

function Route() {
  return (
    <g stroke={wine} strokeLinejoin="round">
      <g transform={`translate(${point(180, 56)})`}>
        {[56, 43, 30].map((r) => (
          <ellipse
            key={r}
            rx={r * 1.35}
            ry={r * 0.62}
            fill={rust}
            fillOpacity=".13"
            stroke={rust}
            strokeOpacity=".6"
            strokeDasharray="3 4"
          />
        ))}
      </g>
      {/* Target armchair */}
      {box(163, 34, 2, 38, 40, 13, wine)}
      {box(163, 34, 15, 38, 10, 33, rust)}
      {box(164, 44, 15, 36, 31, 9, tint(rust, 77))}
      {box(160, 36, 11, 7, 38, 21, rust)}
      {box(197, 36, 11, 7, 38, 21, rust)}
      <g transform={`translate(${point(182, 53, 60)})`}>
        <path
          d="M0 0C-3 -5 -16 -18 -16 -28A16 16 0 1 1 16 -28C16 -18 3 -5 0 0Z"
          fill={wine}
          stroke={paper}
          strokeWidth="2"
        />
        <circle cy="-28" r="6" fill={paper} stroke="none" />
      </g>
      <path
        d="M189 287L268 219L327 277Z"
        fill={wood}
        fillOpacity=".22"
        stroke={wood}
        strokeDasharray="4 3"
      />
      <path
        d="M193 288Q234 260 271 266T326 259T362 215"
        fill="none"
        strokeWidth="3"
        strokeDasharray="6 7"
        strokeLinecap="round"
      />
      {[
        [271, 266],
        [326, 259],
        [362, 215],
      ].map(([x, y]) => (
        <circle key={x} cx={x} cy={y} r="5" fill={paper} strokeWidth="2.5" />
      ))}
      {/* RGB-D robot */}
      <g transform="translate(189 287)" strokeWidth="1.6">
        <ellipse cy="4" rx="28" ry="13" fill={wine} opacity=".2" stroke="none" />
        <path d="M-24 -15V-2A24 12 0 0 0 24 -2V-15Z" fill={wine} />
        <path d="M-24 -20V-10A24 12 0 0 0 24 -10V-20Z" fill={cream} />
        <ellipse cy="-20" rx="24" ry="12" fill={paper} />
        <path d="M-10 -29V-22A10 5 0 0 0 10 -22V-29Z" fill={rust} />
        <ellipse cy="-29" rx="10" ry="5" fill={paper} />
        <path d="M8 -9L19 -13" strokeWidth="3" />
      </g>
    </g>
  );
}

export default function Pipeline() {
  return (
    <svg viewBox="0 0 540 472" width="100%" role="img" aria-labelledby="pipeline-title">
      <title id="pipeline-title">
        From RGB-D and odometry to a CLIP frontier map, then a detected chair and a PointNav waypoint
      </title>
      <defs>
        <pattern id="dots" width="13" height="13" patternUnits="userSpaceOnUse">
          <circle cx="1" cy="1" r=".9" fill={wood} opacity=".38" />
        </pattern>
      </defs>
      <rect x="4" y="12" width="530" height="342" fill="url(#dots)" />
      <g stroke={line} strokeWidth="1" fill="none" opacity=".65">
        <path d="M4 23h12m-6 -6v12M524 23h12m-6 -6v12M4 349h12m-6 -6v12M524 349h12m-6 -6v12" />
      </g>
      <Room />
      <Route />
      <g textAnchor="middle" fill={wine} fontFamily="var(--ifm-font-family-monospace)" fontSize="13">
        {['I · Initialize', 'II · Explore', 'III · Approach'].map((stage, i) => (
          <text key={stage} x={80 + i * 188} y="400" fontWeight="600">
            {stage}
          </text>
        ))}
        <path
          d="M151 395h34l-6 -5m6 5l-6 5M348 395h34l-6 -5m6 5l-6 5"
          fill="none"
          stroke={wood}
          strokeWidth="1.6"
        />
        <g fill={line} fontFamily="var(--ifm-font-family-base)" fontWeight="500" fontSize="13.5">
          <text x="80" y="424">
            RGB-D camera
            <tspan x="80" dy="19">
              + odometry
            </tspan>
          </text>
          <text x="268" y="424">
            CLIP-ViT-B/32
            <tspan x="268" dy="19">
              Cosine value map
            </tspan>
            <tspan x="268" dy="19">
              + frontiers
            </tspan>
          </text>
          <text x="451" y="424">
            YOLOv7-W6 + MobileSAM
            <tspan x="451" dy="19">
              nanoLLaVA VQA (opt.)
            </tspan>
            <tspan x="451" dy="19">
              → PointNav waypoint
            </tspan>
          </text>
        </g>
      </g>
    </svg>
  );
}
