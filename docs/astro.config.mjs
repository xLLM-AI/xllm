// @ts-check
import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import starlightThemeRapide from 'starlight-theme-rapide';
import rehypeSimpleIcons from './src/plugins/rehypeSimpleIcons.mjs';
import remarkReadmeHomepage from './src/plugins/remarkReadmeHomepage.mjs';

/**
 * Replaces the theme picker installed by `starlight-theme-rapide`.
 *
 * Starlight plugins run in order, so registering the override here (after the
 * Rapide plugin) avoids its component-conflict warning while still swapping in
 * the picker that can return to automatic system appearance mode.
 *
 * @type {import('@astrojs/starlight/types').StarlightPlugin}
 */
const docsThemeSelect = {
	name: 'docs-theme-select',
	hooks: {
		'config:setup'({ config, updateConfig }) {
			updateConfig({
				components: {
					...(config.components ?? {}),
					ThemeSelect: './src/components/ThemeSelect.astro',
				},
			});
		},
	},
};

// https://astro.build/config
export default defineConfig({
	markdown: {
		remarkPlugins: [remarkReadmeHomepage],
		rehypePlugins: [rehypeSimpleIcons],
	},
	integrations: [
		starlight({
			plugins: [starlightThemeRapide(), docsThemeSelect],
			customCss: ['./src/styles/theme.css'],
			lastUpdated: true,
			components: {
				Head: './src/components/Head.astro',
				Header: './src/components/Header.astro',
				Hero: './src/components/Hero.astro',
				MarkdownContent: './src/components/MarkdownContent.astro',
				PageTitle: './src/components/PageTitle.astro',
				Sidebar: './src/components/Sidebar.astro',
				SiteTitle: './src/components/SiteTitle.astro',
				TwoColumnContent: './src/components/TwoColumnContent.astro',
			},
			title: {
				en: 'xLLM',
				'zh-CN': 'xLLM',
			},
			locales: {
				en: {
					label: 'EN',
					lang: 'en',
				},
				zh: {
					label: '中',
					lang: 'zh-CN',
				},
			},
			defaultLocale: 'en',
			logo: {
				src: './src/assets/logo_with_llm.png',
				alt: 'xLLM',
				replacesTitle: true,
			},
			social: [{ icon: 'github', label: 'GitHub', href: 'https://github.com/xLLM-AI/xllm' }],
			sidebar: [
				{ label: 'Home', translations: { 'zh-CN': '主页' }, slug: '' },
				{
					label: 'Getting Started',
					translations: { 'zh-CN': '开始使用' },
					items: [
						'getting_started/quick_start',
						'getting_started/launch_xllm',
						{
							label: 'Supported Models',
							translations: { 'zh-CN': '模型支持列表' },
							slug: 'supported_models',
						},
						{
							label: 'CLI Reference',
							translations: { 'zh-CN': 'CLI 参考' },
							slug: 'cli_reference',
						},
					],
				},
				{
					label: 'Hardware',
					translations: { 'zh-CN': '硬件' },
					items: [
						{
							label: 'Hardware Platforms',
							translations: { 'zh-CN': '硬件平台' },
							slug: 'hardware/overview',
						},
						{
							label: 'Ascend NPU',
							translations: { 'zh-CN': '昇腾 NPU' },
							slug: 'hardware/ascend_npu',
						},
						{
							label: 'Cambricon MLU',
							translations: { 'zh-CN': '寒武纪 MLU' },
							slug: 'hardware/cambricon_mlu',
						},
						{
							label: 'Hygon DCU',
							translations: { 'zh-CN': '海光 DCU' },
							slug: 'hardware/hygon_dcu',
						},
						{
							label: 'MetaX MACA',
							translations: { 'zh-CN': '沐曦 MACA' },
							slug: 'hardware/metax_maca',
						},
						{
							label: 'Mthreads MUSA',
							translations: { 'zh-CN': '摩尔线程 MUSA' },
							slug: 'hardware/musa',
						},
						{
							label: 'NVIDIA GPU',
							translations: { 'zh-CN': '英伟达 GPU' },
							slug: 'hardware/nvidia_gpu',
						},
					],
				},
				{
					label: 'User Guide',
					translations: { 'zh-CN': '用户指南' },
					items: [
						{
							label: 'Overview',
							translations: { 'zh-CN': '概览' },
							slug: 'user_guide',
						},
						{
							label: 'Basic Usage',
							translations: { 'zh-CN': '基础使用' },
							items: [
								'basic_usage/multi_machine',
								'basic_usage/online_service',
								{
									slug: 'basic_usage/openai_api',
									attrs: { class: 'online-service-child' },
								},
								{
									slug: 'basic_usage/openai_api_vision',
									attrs: { class: 'online-service-child' },
								},
								{
									slug: 'basic_usage/openai_api_images',
									attrs: { class: 'online-service-child' },
								},
								{
									slug: 'basic_usage/openai_api_embeddings',
									attrs: { class: 'online-service-child' },
								},
								{
									slug: 'basic_usage/anthropic_api',
									attrs: { class: 'online-service-child' },
								},
								'basic_usage/offline_service',
							],
						},
						{
							label: 'Advanced Features',
							translations: { 'zh-CN': '高级功能' },
							autogenerate: { directory: 'features' },
						},
						{
							label: 'xLLM Service',
							items: [
								'xllm_service/overview',
								'xllm_service/getting_started',
								'xllm_service/kv_events',
								'xllm_service/kv_events_validation',
							],
						},
					],
				},
				{
					label: 'CookBook',
					translations: { 'zh-CN': '实践指南' },
					items: [
						{
							label: 'Overview',
							translations: { 'zh-CN': '概览' },
							slug: 'cookbook',
						},
						{
							label: 'Autoregressive Models',
							translations: { 'zh-CN': '自回归模型' },
							collapsed: false,
							items: [
								{
									label: 'Qwen',
									translations: { 'zh-CN': 'Qwen' },
									collapsed: true,
									items: [
										{
											label: 'Qwen3.5',
											translations: { 'zh-CN': 'Qwen3.5' },
											slug: 'cookbook/autoregressive_models/qwen/qwen3_5',
										},
										{
											label: 'Qwen3',
											translations: { 'zh-CN': 'Qwen3' },
											slug: 'cookbook/autoregressive_models/qwen/qwen3',
										},
										{
											label: 'Qwen3-Next',
											translations: { 'zh-CN': 'Qwen3-Next' },
											slug: 'cookbook/autoregressive_models/qwen/qwen3_next',
										},
										{
											label: 'Qwen3-VL',
											translations: { 'zh-CN': 'Qwen3-VL' },
											slug: 'cookbook/autoregressive_models/qwen/qwen3_vl',
										},
										{
											label: 'Qwen2.5-VL',
											translations: { 'zh-CN': 'Qwen2.5-VL' },
											slug: 'cookbook/autoregressive_models/qwen/qwen2_5_vl',
										},
									],
								},
								{
									label: 'DeepSeek',
									translations: { 'zh-CN': 'DeepSeek' },
									collapsed: true,
									items: [
										{
											label: 'DeepSeek-V4.1-Flash-1017',
											translations: { 'zh-CN': 'DeepSeek-V4.1-Flash-1017' },
											slug: 'cookbook/autoregressive_models/deepseek/deepseek_v4_1_flash',
										},
										{
											label: 'DeepSeek-V4',
											translations: { 'zh-CN': 'DeepSeek-V4' },
											slug: 'cookbook/autoregressive_models/deepseek/deepseek_v4',
										},
										{
											label: 'DeepSeek-V3.2',
											translations: { 'zh-CN': 'DeepSeek-V3.2' },
											slug: 'cookbook/autoregressive_models/deepseek/deepseek_v3_2',
										},
										{
											label: 'DeepSeek-V3.1',
											translations: { 'zh-CN': 'DeepSeek-V3.1' },
											slug: 'cookbook/autoregressive_models/deepseek/deepseek_v3_1',
										},
										{
											label: 'DeepSeek-V3',
											translations: { 'zh-CN': 'DeepSeek-V3' },
											slug: 'cookbook/autoregressive_models/deepseek/deepseek_v3',
										},
										{
											label: 'DeepSeek-R1',
											translations: { 'zh-CN': 'DeepSeek-R1' },
											slug: 'cookbook/autoregressive_models/deepseek/deepseek_r1',
										},
									],
								},
								{
									label: 'GLM',
									translations: { 'zh-CN': 'GLM' },
									collapsed: true,
									items: [
										{
											label: 'GLM-5.4',
											translations: { 'zh-CN': 'GLM-5.4' },
											slug: 'cookbook/autoregressive_models/glm/glm_5_4',
										},
                                                                                {
                                                                                        label: 'GLM-5.3-Flash',
                                                                                        translations: { 'zh-CN': 'GLM-5.3-Flash' },
                                                                                        slug: 'cookbook/autoregressive_models/glm/glm_5_3_flash',
                                                                                },
										{
											label: 'GLM-5.2',
											translations: { 'zh-CN': 'GLM-5.2' },
											slug: 'cookbook/autoregressive_models/glm/glm_5_2',
										},
										{
											label: 'GLM-5.1',
											translations: { 'zh-CN': 'GLM-5.1' },
											slug: 'cookbook/autoregressive_models/glm/glm_5_1',
										},
										{
											label: 'GLM-5',
											translations: { 'zh-CN': 'GLM-5' },
											slug: 'cookbook/autoregressive_models/glm/glm_5',
										},
									],
								},
								{
									label: 'MiniMax',
									translations: { 'zh-CN': 'MiniMax' },
									collapsed: true,
									items: [
										{
											label: 'MiniMax-M3.1-Flash',
											translations: { 'zh-CN': 'MiniMax-M3.1-Flash' },
											slug: 'cookbook/autoregressive_models/minimax/minimax_m3_1_flash',
										},
										{
											label: 'MiniMax-M3',
											translations: { 'zh-CN': 'MiniMax-M3' },
											slug: 'cookbook/autoregressive_models/minimax/minimax_m3',
										},
									],
								},
							],
						},
						{
							label: 'Diffusion Models',
							translations: { 'zh-CN': '扩散模型' },
							collapsed: false,
							items: [
								{
									label: 'Flux',
									translations: { 'zh-CN': 'Flux' },
									collapsed: true,
									items: [
										{
											label: 'Flux',
											translations: { 'zh-CN': 'Flux' },
											slug: 'cookbook/diffusion_models/flux/flux',
										},
										{
											label: 'Flux2',
											translations: { 'zh-CN': 'Flux2' },
											slug: 'cookbook/diffusion_models/flux/flux2',
										},
									],
								},
								{
									label: 'Wan',
									translations: { 'zh-CN': 'Wan' },
									collapsed: true,
									items: [
										{
											label: 'Wan2.1',
											translations: { 'zh-CN': 'Wan2.1' },
											slug: 'cookbook/diffusion_models/wan/wan2_1',
										},
										{
											label: 'Wan2.2',
											translations: { 'zh-CN': 'Wan2.2' },
											slug: 'cookbook/diffusion_models/wan/wan2_2',
										},
									],
								},
								{
									label: 'Qwen-Image',
									translations: { 'zh-CN': 'Qwen-Image' },
									collapsed: true,
									items: [
										{
											label: 'Qwen-Image',
											translations: { 'zh-CN': 'Qwen-Image' },
											slug: 'cookbook/diffusion_models/qwen_image/qwen_image',
										},
									],
								},
								{
									label: 'MiniMax',
									translations: { 'zh-CN': 'MiniMax' },
									collapsed: true,
									items: [
										{
											label: 'MiniMax-H3',
											translations: { 'zh-CN': 'MiniMax-H3' },
											slug: 'cookbook/diffusion_models/minimax/minimax_h3',
										},
										{
											label: 'MiniMax-H3-Image',
											translations: { 'zh-CN': 'MiniMax-H3-Image' },
											slug: 'cookbook/diffusion_models/minimax/minimax_h3_image',
										},
									],
								},
							],
						},
					],
				},
				{
					label: 'Developer Guide',
					translations: { 'zh-CN': '开发者指南' },
					items: [
						{
							label: 'Overview',
							translations: { 'zh-CN': '概览' },
							slug: 'dev_guide',
						},
						'dev_guide/code_arch',
						'dev_guide/dit_architecture',
						'design/cpp_framework_python_model_architecture',
						'design/graph_mode_design',
						'dev_guide/ai_coding_workflow',
						'dev_guide/xllm_kernel_dev',
						'dev_guide/tilelang_ascend_kernel_dev',
						'dev_guide/auto_config_dev',
						'dev_guide/accuracy_testing',
						'dev_guide/performance_testing',
						'dev_guide/online_profiling',
					],
				},
			],
		}),
	],
});
