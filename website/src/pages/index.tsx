import React, {useState} from 'react';
import Link from '@docusaurus/Link';
import useBrokenLinks from '@docusaurus/useBrokenLinks';
import useDocusaurusContext from '@docusaurus/useDocusaurusContext';
import Layout from '@theme/Layout';
import CodeBlock from '@theme/CodeBlock';
import Pipeline from '../components/Pipeline';
import Resources from '../../docs/_table1.md';
import Ablations from '../../docs/_table2.md';
import Latency from '../../docs/_table3.md';
import Timings from '../../docs/_table4.md';
import Validation from '../../docs/_table5.md';
import styles from './index.module.css';

const paper = 'https://arxiv.org/abs/2406.03015';

function Section({id, children}: {id: string; children: React.ReactNode}) {
  useBrokenLinks().collectAnchor(id);
  return (
    <section id={id} className={styles.section}>
      {children}
    </section>
  );
}

const icons = {
  paper: 'M6 3h8l5 5v13H5V3h1m8 0v6h5M9 13h6m-6 4h6',
  code: 'm7 7-5 5 5 5m10-10 5 5-5 5M14 4l-4 16',
  docs: 'M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14',
  bib: 'M10 5H5v7h5c0 4-2 6-5 7m14-14h-5v7h5c0 4-2 6-5 7',
  copy: 'M9 9h12v12H9zM5 15H3V3h12v2',
};
function Icon({name}: {name: keyof typeof icons}) {
  return (
    <svg
      width="17"
      height="17"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeLinecap="round"
      strokeLinejoin="round"
      strokeWidth="1.8"
      aria-hidden="true"
    >
      <path d={icons[name]} />
    </svg>
  );
}

const stats = [
  ['54.05%', 'HM3D val SR', '+1.55 pp vs VLFM', 5],
  ['29.42%', 'HM3D val SPL', '−0.98 pp vs VLFM', 5],
  ['2,774 MiB', 'Peak VRAM', '2.3× less than 6,494 MiB', 1],
  ['231.5M', 'Total params', 'vs 1.56B VLFM', 5],
];

function Hero() {
  const {siteConfig} = useDocusaurusContext();
  return (
    <section id="hero" aria-label="Overview">
      <div className={styles.hero}>
        <div>
          <span className={styles.venue}>ICTERI · 2024</span>
          <h1>
            {siteConfig.title}
            <span>{siteConfig.tagline}</span>
          </h1>
          <p>
            Given an object name, a robot uses visual clues to decide where to look next. Smaller vision
            models help it find more targets on HM3D with less than half the GPU memory of VLFM.
          </p>
          <div className={styles.authors}>
            <a href="https://dmytro-kuzmenko.github.io/">Dmytro Kuzmenko</a>
            <span> · </span>
            <a href="https://nshvai.github.io/">Nadiya Shvai</a>
          </div>
          <div className={styles.affiliation}>National University of Kyiv-Mohyla Academy (NaUKMA)</div>
          <div className={styles.actions}>
            <a href={paper}>
              <Icon name="paper" />
              Paper (arXiv)
            </a>
            <a href="https://github.com/dmytro-kuzmenko/vlfm-efficient">
              <Icon name="code" />
              Code
            </a>
            <Link to="/docs/getting-started">
              <Icon name="docs" />
              Docs
            </Link>
            <Link to="#cite">
              <Icon name="bib" />
              BibTeX
            </Link>
          </div>
          <div className={styles.meta}>arXiv:2406.03015 · HM3D ObjectNav</div>
        </div>
        <Pipeline />
      </div>
      <div className={styles.stats} aria-label="Published results, Kuzmenko and Shvai, ICTERI 2024">
        {stats.map(([value, name, delta, table]) => (
          <div key={name}>
            <strong>{value}</strong>
            <b>{name}</b>
            <span>{delta}</span>
            <Link to={`/docs/benchmarks#table-${table}`}>Table {table}</Link>
          </div>
        ))}
      </div>
    </section>
  );
}

const components = ['Vision-language model', 'Detector', 'MobileSAM', 'nanoLLaVA'];
const baseline = ['BLIP-2', 'YOLOv7-E6E', 'MobileSAM'];
const efficient = ['CLIP-ViT-B/32', 'YOLOv7-W6', 'MobileSAM'];
const setups = [
  {name: 'VLFM baseline', params: '1.56B', models: baseline, memory: [2976, 3032, 486]},
  {
    name: 'VLFM + CLIP + VQA',
    params: '1.33B',
    models: [...efficient, 'nanoLLaVA'],
    memory: [806, 1482, 486, 6002],
  },
  {name: 'VLFM-Efficient final', params: '231.5M', models: efficient, memory: [806, 1482, 486]},
];
const total = (values: number[]) => values.reduce((a, b) => a + b, 0);
const max = Math.max(...setups.map((s) => total(s.memory)));
function Method() {
  return (
    <Section id="method">
      <div className={styles.label}>01 · Method</div>
      <h2>How it works</h2>
      <p>
        VLFM-Efficient replaces two HTTP services and keeps the upstream navigation code intact. The
        default setup drops GroundingDINO because YOLOv7 covers all six HM3D goals.
      </p>
      <ol className={styles.steps}>
        <li>
          <h3>Initialize</h3>Start with an object name, RGB-D frames and odometry. Reset the maps for
          each episode.
        </li>
        <li>
          <h3>Explore</h3>CLIP-ViT-B/32 replaces BLIP-2. Cosine similarity between the goal text and each
          view guides the robot toward promising edges of explored space.
        </li>
        <li>
          <h3>Approach</h3>YOLOv7-W6 replaces E6E. MobileSAM isolates the object so depth can give
          PointNav a waypoint. Optionally, nanoLLaVA checks the outline first.
        </li>
      </ol>
      <figure className={styles.chart}>
        <h3>VRAM and parameter count</h3>
        <div className={styles.legend}>
          {components.map((name) => (
            <span key={name}>{name}</span>
          ))}
        </div>
        {setups.map(({name, params, memory, models}) => (
          <div className={styles.row} key={name}>
            <b>{name}</b>
            <div className={styles.bar}>
              {memory.map((value, i) => {
                const label = `${models[i]} · ${value.toLocaleString('en-US')} MiB`;
                return (
                  <span
                    key={i}
                    style={{width: `${(100 * value) / max}%`}}
                    title={label}
                    role="img"
                    aria-label={label}
                  />
                );
              })}
            </div>
            <strong>{total(memory).toLocaleString('en-US')} MiB</strong>
            <span>{params}</span>
          </div>
        ))}
        <figcaption>
          VRAM totals sum the model allocations in <Link to="/docs/benchmarks#table-1">Table 1</Link>.
          Parameter counts come from <Link to="/docs/benchmarks#table-5">Table 5</Link>.
        </figcaption>
      </figure>
    </Section>
  );
}

const tabs = [
  {
    label: 'HM3D val',
    content: (
      <>
        <h3>Table 5 · HM3D val, 2,000 episodes</h3>
        <div className={styles.validation}>
          <Validation />
        </div>
        <p>
          With VQA, CLIP and W6 reached 70% success across just two scenes on val-mini. That advantage
          disappeared on the more diverse full split. Removing VQA improved success by 0.70 percentage
          points and SPL by 2.18 points.
        </p>
      </>
    ),
  },
  {
    label: 'Val-mini ablations',
    content: (
      <>
        <h3>Table 2 · HM3D val-mini, 30 episodes</h3>
        <Ablations />
        <p>
          B/32 and B/16 denote CLIP ViT models. Detectors are YOLOv7 variants. Both B/32 + E6E + VQA rows
          appear as published.
        </p>
        <h3>Table 3 · Steps per episode and latency per call</h3>
        <Latency />
        <p>
          With CLIP and VQA, W6 cut detection time from 206.2 to 167.6 ms compared with E6E. The robot
          needed seven more steps per episode on average, offsetting part of the saving.
        </p>
      </>
    ),
  },
  {
    label: 'Component resources',
    content: (
      <div className={styles.columns}>
        <div>
          <h3>Table 1 · Model resources</h3>
          <Resources />
        </div>
        <div>
          <h3>Table 4 · Total time on val-mini</h3>
          <Timings />
          <p>
            Adding nanoLLaVA alone requires 6,002 MiB, more than twice the memory of the three final
            models combined.
          </p>
        </div>
      </div>
    ),
  },
];

function Results() {
  const [selected, select] = useState(0);
  return (
    <Section id="results">
      <div className={styles.label}>02 · Results</div>
      <h2>Navigation benchmarks</h2>
      <p>
        Published reference results from <a href={paper}>Kuzmenko &amp; Shvai (ICTERI 2024)</a>. Success
        rate (SR) counts goals reached. SPL also rewards shorter paths.
      </p>
      <div role="tablist" aria-label="Published comparisons" className={styles.tabs}>
        {tabs.map(({label}, i) => (
          <button
            key={i}
            role="tab"
            id={`tab-${i}`}
            aria-selected={selected === i}
            aria-controls="comparison"
            tabIndex={selected === i ? 0 : -1}
            onClick={() => select(i)}
            onKeyDown={(event) => {
              const next = {
                ArrowRight: (i + 1) % tabs.length,
                ArrowLeft: (i + tabs.length - 1) % tabs.length,
                Home: 0,
                End: tabs.length - 1,
              }[event.key];
              if (next === undefined) return;
              event.preventDefault();
              select(next);
              document.getElementById(`tab-${next}`)?.focus();
            }}
          >
            {label}
          </button>
        ))}
      </div>
      <div
        className={styles.panel}
        role="tabpanel"
        id="comparison"
        tabIndex={0}
        aria-labelledby={`tab-${selected}`}
      >
        {tabs[selected].content}
      </div>
      <Link to="/docs/benchmarks">Read all five tables →</Link>
    </Section>
  );
}

function Quickstart() {
  return (
    <Section id="code">
      <div className={styles.label}>03 · Code</div>
      <h2>Quickstart</h2>
      <div className={styles.columns}>
        <article>
          <h3>Offline Smoke Check</h3>
          <p>
            Run three synthetic episodes from the repository root. Once installed, the check needs no
            network, GPU or dataset.
          </p>
          <CodeBlock language="bash">{`python -m pip install -e ".[dev]"
python -m pytest -v
python scripts/run_eval.py --mode smoke --episodes 3`}</CodeBlock>
        </article>
        <article>
          <h3>GPU + Habitat HM3D</h3>
          <p>
            After <Link to="/docs/getting-started">setting up both environments</Link>, start perception
            in one terminal and run full validation in the Habitat terminal.
          </p>
          <CodeBlock language="bash">{`# Perception
python scripts/launch_servers.py --config configs/default_clip_w6.yaml
# Habitat
python scripts/run_eval.py --mode habitat --vlfm-root ../vlfm --split configs/splits/hm3d_val.yaml`}</CodeBlock>
        </article>
      </div>
      <p>
        COCO-80 covers all six HM3D goals but misses some MP3D classes. See{' '}
        <Link to="/docs/configs-and-ablations">configs and ablations</Link> for the category lists.
      </p>
    </Section>
  );
}

const bibtex = `@inproceedings{kuzmenko2024balancing,
  title={Balancing Performance and Efficiency in Zero-shot Robotic Navigation},
  author={Kuzmenko, Dmytro and Shvai, Nadiya},
  booktitle={ICTERI},
  year={2024},
  eprint={2406.03015},
  archivePrefix={arXiv},
  primaryClass={cs.RO}
}`;

function Citation() {
  const [label, setLabel] = useState('Copy BibTeX');
  async function copy() {
    try {
      await navigator.clipboard.writeText(bibtex);
      setLabel('Copied');
    } catch {
      setLabel('Select and copy below');
    }
    window.setTimeout(() => setLabel('Copy BibTeX'), 2500);
  }
  return (
    <Section id="cite">
      <div className={styles.label}>04 · Cite</div>
      <div className={styles.cite}>
        <h2>Citation</h2>
        <button type="button" onClick={copy} aria-live="polite">
          <Icon name="copy" />
          {label}
        </button>
      </div>
      <pre>
        <code>{bibtex}</code>
      </pre>
    </Section>
  );
}

export default function Home() {
  const {siteConfig} = useDocusaurusContext();
  return (
    <Layout description={siteConfig.tagline}>
      <main className={styles.page}>
        <Hero />
        <Method />
        <Results />
        <Quickstart />
        <Citation />
      </main>
    </Layout>
  );
}
