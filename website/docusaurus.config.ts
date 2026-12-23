import type {Config} from '@docusaurus/types';
import type {Options, ThemeConfig} from '@docusaurus/preset-classic';

const repo = 'https://github.com/dmytro-kuzmenko/vlfm-efficient';
const prismTheme = {
  plain: {color: 'var(--ink)', backgroundColor: 'var(--surface)'},
  styles: [],
};

export default {
  title: 'VLFM-Efficient',
  tagline: 'Balancing Performance and Efficiency in Zero-shot Robotic Navigation',
  url: 'https://dmytro-kuzmenko.github.io',
  baseUrl: '/vlfm-efficient/',
  organizationName: 'dmytro-kuzmenko',
  projectName: 'vlfm-efficient',
  trailingSlash: false,
  favicon: 'img/favicon.svg',
  onBrokenLinks: 'throw',
  onBrokenAnchors: 'throw',
  markdown: {hooks: {onBrokenMarkdownLinks: 'throw'}},
  stylesheets: [
    'https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Newsreader:opsz,wght@6..72,400;6..72,500;6..72,600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap',
  ],
  presets: [
    [
      'classic',
      {
        blog: false,
        docs: {sidebarPath: './sidebars.ts'},
        theme: {customCss: './src/css/custom.css'},
      } satisfies Options,
    ],
  ],
  themeConfig: {
    colorMode: {defaultMode: 'light', respectPrefersColorScheme: true},
    navbar: {
      title: 'vlfm-efficient',
      logo: {alt: '', src: 'img/favicon.svg'},
      items: [
        {label: 'Method', to: '/#method', position: 'right', activeBaseRegex: '^$'},
        {label: 'Results', to: '/#results', position: 'right', activeBaseRegex: '^$'},
        {label: 'Docs', to: '/docs/getting-started', activeBasePath: 'docs', position: 'right'},
        {label: 'Cite', to: '/#cite', position: 'right', activeBaseRegex: '^$'},
        {label: 'GitHub', href: repo, position: 'right'},
      ],
    },
    footer: {
      copyright: 'vlfm-efficient · Dmytro Kuzmenko &amp; Nadiya Shvai · ICTERI 2024',
      links: [
        {label: 'arXiv:2406.03015', href: 'https://arxiv.org/abs/2406.03015'},
        {label: 'GitHub', href: repo},
        {label: 'Dmytro Kuzmenko', href: 'https://dmytro-kuzmenko.github.io/'},
      ],
    },
    prism: {theme: prismTheme, darkTheme: prismTheme, additionalLanguages: ['bash']},
  } satisfies ThemeConfig,
} satisfies Config;
