import {
  AlertTriangle,
  ArrowRight,
  ChevronDown,
  FlaskConical,
  Info,
  Menu,
  Microscope,
  ScanLine,
  ShieldCheck,
  X,
} from 'lucide-react';
import { useState } from 'react';
import { Link } from 'react-router-dom';
import { AttributionOverlayGraphic, ChestRadiographGraphic } from '../components/imaging/XaiViewport';
import { LogoMark } from '../components/ui/LogoMark';
import { CLASSIFIERS } from '../mocks/mockData';

export function LandingPage() {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [demoViewMode, setDemoViewMode] = useState<'original' | 'gradcam'>('gradcam');

  return (
    <div id="top" className="min-h-screen bg-surface text-on-surface flex flex-col">
      {/* Top Navigation */}
      <header className="sticky top-0 z-40 bg-surface-card border-b border-outline">
        <div className="max-w-7xl mx-auto px-md sm:px-lg h-16 flex items-center justify-between gap-md">
          <a
            href="#top"
            className="flex items-center gap-xs focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary rounded-sm"
          >
            <LogoMark size={32} />
            <span className="font-title text-title-lg text-on-surface tracking-tight">RadiLens</span>
          </a>

          <nav aria-label="Primary" className="hidden lg:flex items-center gap-lg">
            <a href="#features" className="font-label text-label-lg text-on-surface-variant hover:text-primary transition-colors duration-state-change">
              Features
            </a>
            <a href="#how-it-works" className="font-label text-label-lg text-on-surface-variant hover:text-primary transition-colors duration-state-change">
              How It Works
            </a>
            <a href="#models" className="font-label text-label-lg text-on-surface-variant hover:text-primary transition-colors duration-state-change">
              Models
            </a>
            <a href="#explainability" className="font-label text-label-lg text-on-surface-variant hover:text-primary transition-colors duration-state-change">
              Explainability
            </a>
            <a href="#about" className="font-label text-label-lg text-on-surface-variant hover:text-primary transition-colors duration-state-change">
              About
            </a>
          </nav>

          <div className="hidden sm:flex items-center gap-sm">
            <Link
              to="/auth/sign-in"
              className="inline-flex items-center justify-center min-h-[40px] px-sm py-xs rounded-sm font-label text-label-lg text-on-surface hover:bg-surface-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary transition-colors duration-state-change"
            >
              Sign In
            </Link>
            <Link
              to="/auth/create-account"
              className="inline-flex items-center justify-center min-h-[40px] px-md py-xs rounded-sm bg-primary text-on-primary font-label text-label-lg hover:bg-primary-hover focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary transition-colors duration-state-change"
            >
              Get Started
            </Link>
          </div>

          <button
            type="button"
            aria-label="Toggle navigation menu"
            aria-expanded={mobileMenuOpen}
            onClick={() => setMobileMenuOpen((o) => !o)}
            className="lg:hidden inline-flex items-center justify-center w-10 h-10 rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
          >
            {mobileMenuOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
          </button>
        </div>

        {/* Mobile Nav Drawer */}
        {mobileMenuOpen && (
          <div className="lg:hidden border-t border-outline bg-surface-card px-md py-md space-y-sm">
            <nav className="flex flex-col gap-xs" aria-label="Mobile Primary">
              {['#features', '#how-it-works', '#models', '#explainability', '#about'].map((href) => (
                <a
                  key={href}
                  href={href}
                  onClick={() => setMobileMenuOpen(false)}
                  className="px-sm py-xs rounded-sm font-label text-label-lg text-on-surface hover:bg-surface-muted capitalize"
                >
                  {href.slice(1).replace('-', ' ')}
                </a>
              ))}
            </nav>
            <div className="pt-sm border-t border-outline flex flex-col gap-xs">
              <Link
                to="/auth/sign-in"
                className="inline-flex items-center justify-center min-h-[40px] px-md rounded-sm border border-outline bg-surface-card text-on-surface font-label text-label-lg"
              >
                Sign In
              </Link>
              <Link
                to="/auth/create-account"
                className="inline-flex items-center justify-center min-h-[40px] px-md rounded-sm bg-primary text-on-primary font-label text-label-lg"
              >
                Get Started for Free
              </Link>
            </div>
          </div>
        )}
      </header>

      <main className="flex-1">
        {/* Hero Section */}
        <section id="features" className="max-w-7xl mx-auto px-md sm:px-lg pt-xl pb-2xl">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-xl items-center">
            <div className="lg:col-span-5 flex flex-col gap-md">
              <div className="inline-flex items-center gap-micro self-start px-xs py-micro rounded-full bg-primary-container text-on-primary-container">
                <FlaskConical className="w-3.5 h-3.5" aria-hidden="true" />
                <span className="font-label text-label-md">Free Research Platform · Research Use Only</span>
              </div>

              <h1 className="font-display text-display-lg-mobile lg:text-display-lg text-on-surface">
                See beyond the prediction.
              </h1>

              <p className="font-body text-body-md text-on-surface-variant max-w-prose">
                Explore pneumonia detection through multiple AI models and transparent, visual explanations of chest X-rays. Built for medical imaging researchers, students, and authorized reviewers.
              </p>

              <div className="flex flex-wrap items-center gap-sm pt-xs">
                <Link
                  to="/auth/create-account"
                  className="inline-flex items-center justify-center gap-xs min-h-11 px-lg py-sm rounded-sm bg-primary text-on-primary font-label text-label-lg hover:bg-primary-hover focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary focus-visible:ring-offset-2 transition-colors duration-state-change"
                >
                  <span>Get Started for Free</span>
                  <ArrowRight className="w-[18px] h-[18px]" aria-hidden="true" />
                </Link>
                <a
                  href="#how-it-works"
                  className="inline-flex items-center justify-center gap-xs min-h-11 px-md py-sm rounded-sm bg-surface-card text-on-surface border border-outline font-label text-label-lg hover:bg-surface-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary transition-colors duration-state-change"
                >
                  Explore How It Works
                </a>
              </div>

              <p className="font-body text-body-sm text-text-muted">
                Individual research accounts · Email/password or Google sign-in · Not for autonomous clinical diagnosis.
              </p>
            </div>

            {/* Product Interface Preview */}
            <div className="lg:col-span-7">
              <div className="bg-surface-card border border-outline rounded-md shadow-sm overflow-hidden">
                <div className="px-md py-sm bg-surface-muted border-b border-outline flex flex-wrap items-center justify-between gap-xs">
                  <div className="flex items-center gap-xs">
                    <ScanLine className="w-[18px] h-[18px] text-primary" aria-hidden="true" />
                    <span className="font-title text-title-md text-on-surface">AI Diagnostic Studio</span>
                    <span className="font-mono text-mono-sm text-text-muted">ANL-DEMO-019</span>
                  </div>
                  <span className="inline-flex items-center gap-micro px-xs py-micro rounded-full bg-warning-container text-on-warning-container">
                    <Info className="w-3.5 h-3.5" aria-hidden="true" />
                    <span className="font-label text-label-md">Illustrative Demo Output</span>
                  </span>
                </div>

                <div className="p-md grid grid-cols-1 sm:grid-cols-12 gap-md">
                  <div className="sm:col-span-7 bg-viewer-canvas rounded-sm p-sm flex flex-col gap-xs">
                    <div className="flex items-center justify-between text-on-viewer-canvas">
                      <span className="font-label text-label-md">Frontal Chest X-Ray · Grad-CAM Overlay</span>
                      <span className="font-mono text-mono-sm text-primary-container">densenet121</span>
                    </div>
                    <div className="grid grid-cols-2 gap-xs">
                      <div className="flex flex-col gap-micro">
                        <div className="w-full aspect-square rounded-xs border border-on-surface-variant/30 overflow-hidden">
                          <ChestRadiographGraphic />
                        </div>
                        <span className="font-label text-label-md text-text-muted text-center">Original</span>
                      </div>
                      <div className="flex flex-col gap-micro">
                        <div className="relative w-full aspect-square rounded-xs border border-on-surface-variant/30 overflow-hidden">
                          <ChestRadiographGraphic />
                          <div className="absolute inset-0">
                            <AttributionOverlayGraphic technique="gradcam" opacity={85} />
                          </div>
                        </div>
                        <span className="font-label text-label-md text-primary-container text-center">Grad-CAM</span>
                      </div>
                    </div>
                  </div>

                  <div className="sm:col-span-5 flex flex-col justify-between gap-sm">
                    <div className="space-y-xs">
                      <span className="font-label text-label-sm uppercase tracking-wider text-text-muted block">
                        Demo Model Outputs
                      </span>
                      {[
                        { id: 'densenet121', pred: 'PNEUMONIA', score: '0.842' },
                        { id: 'resnet18', pred: 'PNEUMONIA', score: '0.781' },
                        { id: 'davit_tiny', pred: 'PNEUMONIA', score: '0.714' },
                        { id: 'vgg16', pred: 'NORMAL', score: '0.440' },
                      ].map((row) => (
                        <div
                          key={row.id}
                          className="p-xs rounded-xs bg-surface border border-outline flex items-center justify-between"
                        >
                          <span className="font-mono text-mono-sm text-on-surface">{row.id}</span>
                          <span
                            className={`font-label text-label-md tabular-nums px-xs py-micro rounded-full ${
                              row.pred === 'PNEUMONIA'
                                ? 'bg-error-container text-on-error-container'
                                : 'bg-success-container text-on-success-container'
                            }`}
                          >
                            {row.score}
                          </span>
                        </div>
                      ))}
                    </div>
                    <p className="font-body text-body-sm text-text-muted">
                      Uncalibrated model scores for research inspection only.
                    </p>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Supported Models */}
        <section id="models" className="max-w-7xl mx-auto px-md sm:px-lg pb-2xl">
          <div className="max-w-2xl mb-lg">
            <h2 className="font-headline text-headline-lg text-on-surface mb-xs">
              Four supported neural architectures
            </h2>
            <p className="font-body text-body-md text-on-surface-variant">
              Run a single architecture in Quick or Detailed mode, or compare up to four side by side in Comparative mode.
            </p>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-md">
            {CLASSIFIERS.map((model) => (
              <article
                key={model.id}
                className="bg-surface-card border border-outline rounded-md p-lg flex flex-col justify-between gap-sm"
              >
                <div>
                  <span className="font-mono text-mono-sm text-primary bg-primary-container px-xs py-micro rounded-xs">
                    {model.id}
                  </span>
                  <h3 className="font-title text-title-lg text-on-surface mt-sm mb-micro">{model.name}</h3>
                  <p className="font-label text-label-md text-text-muted mb-xs">{model.architecture}</p>
                  <p className="font-body text-body-sm text-on-surface-variant">{model.summary}</p>
                </div>
                <span className="font-label text-label-md text-on-surface-variant pt-sm border-t border-outline">
                  Supports Grad-CAM, Grad-CAM++, LIME, SHAP
                </span>
              </article>
            ))}
          </div>
        </section>

        {/* Explainability & Interactive Comparison */}
        <section id="explainability" className="bg-surface-card border-y border-outline py-2xl">
          <div className="max-w-7xl mx-auto px-md sm:px-lg grid grid-cols-1 lg:grid-cols-12 gap-xl items-center">
            <div className="lg:col-span-6 flex flex-col gap-md">
              <h2 className="font-headline text-headline-lg text-on-surface">
                Four explainability methods, one aligned canvas
              </h2>
              <p className="font-body text-body-md text-on-surface-variant">
                Every attribution map is aligned to the exact observed radiograph dimensions—never stretched over unobserved regions. Compare gradient-based activation maps with perturbation-based signed contributions.
              </p>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-sm">
                <div className="p-md rounded-sm bg-surface border border-outline">
                  <div className="font-title text-title-md text-on-surface mb-micro">Grad-CAM &amp; Grad-CAM++</div>
                  <p className="font-body text-body-sm text-on-surface-variant">
                    Sequential class-discriminative activation heatmaps from target convolutional or attention blocks.
                  </p>
                </div>
                <div className="p-md rounded-sm bg-surface border border-outline">
                  <div className="font-title text-title-md text-on-surface mb-micro">LIME &amp; SHAP</div>
                  <p className="font-body text-body-sm text-on-surface-variant">
                    Signed superpixel and Shapley attributions separating positive and negative class evidence.
                  </p>
                </div>
              </div>

              <div className="p-sm rounded-sm bg-warning-container/60 border border-warning/30 flex items-start gap-xs">
                <AlertTriangle className="w-[18px] h-[18px] text-on-warning-container mt-micro shrink-0" aria-hidden="true" />
                <p className="font-body text-body-sm text-on-warning-container">
                  Attribution maps explain model behavior. They are not confirmed lesion boundaries or clinical diagnoses.
                </p>
              </div>
            </div>

            <div className="lg:col-span-6 bg-viewer-canvas rounded-md p-md border border-outline-strong">
              <div className="flex flex-wrap items-center justify-between gap-xs mb-sm">
                <span className="font-label text-label-md text-on-viewer-canvas">
                  Interactive Demo Comparison (Illustrative)
                </span>
                <div className="inline-flex rounded-sm bg-on-surface p-micro" role="group" aria-label="Image comparison mode">
                  <button
                    type="button"
                    onClick={() => setDemoViewMode('original')}
                    className={`px-sm py-micro rounded-xs font-label text-label-md ${
                      demoViewMode === 'original'
                        ? 'bg-primary text-on-primary'
                        : 'text-outline-strong hover:text-on-viewer-canvas'
                    }`}
                  >
                    Original
                  </button>
                  <button
                    type="button"
                    onClick={() => setDemoViewMode('gradcam')}
                    className={`px-sm py-micro rounded-xs font-label text-label-md ${
                      demoViewMode === 'gradcam'
                        ? 'bg-primary text-on-primary'
                        : 'text-outline-strong hover:text-on-viewer-canvas'
                    }`}
                  >
                    Grad-CAM Overlay
                  </button>
                </div>
              </div>
              <div className="relative aspect-square max-h-[360px] mx-auto overflow-hidden rounded-sm">
                <ChestRadiographGraphic />
                {demoViewMode === 'gradcam' && (
                  <div className="absolute inset-0">
                    <AttributionOverlayGraphic technique="gradcam" opacity={85} />
                  </div>
                )}
              </div>
              <div className="mt-sm flex items-center justify-between text-label-md text-outline-strong">
                <span>Target Class: PNEUMONIA (Demo)</span>
                <span>Aspect Ratio Preserved · 1:1</span>
              </div>
            </div>
          </div>
        </section>

        {/* Three-step Workflow */}
        <section id="how-it-works" className="max-w-7xl mx-auto px-md sm:px-lg py-2xl">
          <div className="max-w-2xl mb-xl">
            <h2 className="font-headline text-headline-lg text-on-surface mb-xs">Three-step research workflow</h2>
            <p className="font-body text-body-md text-on-surface-variant">
              From frontal radiograph upload and reviewer screening to multi-model explainability and A4 research reporting.
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-lg">
            <div className="bg-surface-card border border-outline rounded-md p-lg flex flex-col gap-xs">
              <span className="font-mono text-mono-sm text-primary">STEP 1</span>
              <h3 className="font-title text-title-lg text-on-surface">Upload &amp; View Screening</h3>
              <p className="font-body text-body-sm text-on-surface-variant">
                Upload JPEG or PNG frontal chest radiographs (up to 25 MiB), link a pseudonymous patient ID or run standalone, and complete reviewer suitability confirmation.
              </p>
            </div>
            <div className="bg-surface-card border border-outline rounded-md p-lg flex flex-col gap-xs">
              <span className="font-mono text-mono-sm text-primary">STEP 2</span>
              <h3 className="font-title text-title-lg text-on-surface">Configure Models &amp; XAI</h3>
              <p className="font-body text-body-sm text-on-surface-variant">
                Choose Quick, Detailed, or Comparative mode, select up to four model–XAI combinations, and enable optional lung segmentation.
              </p>
            </div>
            <div className="bg-surface-card border border-outline rounded-md p-lg flex flex-col gap-xs">
              <span className="font-mono text-mono-sm text-primary">STEP 3</span>
              <h3 className="font-title text-title-lg text-on-surface">Inspect &amp; Export Report</h3>
              <p className="font-body text-body-sm text-on-surface-variant">
                Explore synchronized attribution viewers, model agreement metrics, and export an A4 research report with full provenance and limitations.
              </p>
            </div>
          </div>
        </section>

        {/* Methodology & Privacy */}
        <section id="about" className="bg-surface-card border-y border-outline py-2xl">
          <div className="max-w-7xl mx-auto px-md sm:px-lg grid grid-cols-1 md:grid-cols-2 gap-lg">
            <div className="p-lg rounded-md bg-surface border border-outline flex flex-col gap-xs">
              <div className="flex items-center gap-xs text-primary">
                <Microscope className="w-5 h-5" aria-hidden="true" />
                <h3 className="font-title text-title-lg text-on-surface">Research Methodology &amp; Limitations</h3>
              </div>
              <p className="font-body text-body-sm text-on-surface-variant">
                RadiLens is strictly for research and educational exploration. It supports frontal chest X-rays (JPEG/PNG) only—not DICOM, CT, MRI, or lateral views. Numerical scores reflect uncalibrated model outputs, and experimental attribution coverage proxies are not validated clinical severity or RALE scores.
              </p>
            </div>
            <div className="p-lg rounded-md bg-surface border border-outline flex flex-col gap-xs">
              <div className="flex items-center gap-xs text-primary">
                <ShieldCheck className="w-5 h-5" aria-hidden="true" />
                <h3 className="font-title text-title-lg text-on-surface">Privacy-Conscious Architecture</h3>
              </div>
              <p className="font-body text-body-sm text-on-surface-variant">
                Individual researcher accounts only—no organization sharing or public buckets. Patient records use pseudonymous identifiers without requiring full names, addresses, or government IDs, and standalone analyses require no patient record at all.
              </p>
            </div>
          </div>
        </section>

        {/* FAQ */}
        <section className="max-w-4xl mx-auto px-md sm:px-lg py-2xl">
          <h2 className="font-headline text-headline-lg text-on-surface mb-lg text-center">
            Frequently asked questions
          </h2>
          <div className="space-y-sm">
            {[
              {
                q: 'Is RadiLens approved for clinical diagnosis?',
                a: 'No. RadiLens is a free, research-stage platform intended exclusively for medical imaging research, education, and authorized review. It must not be used for autonomous clinical diagnosis or treatment decisions.',
                open: true,
              },
              {
                q: 'What image formats are supported?',
                a: 'RadiLens accepts frontal chest radiographs in JPEG and PNG formats up to 25 MiB, 8192×8192 pixels, and 40 megapixels. DICOM, CT, MRI, and lateral chest X-rays are not supported.',
                open: false,
              },
              {
                q: 'Do I have to create a patient record for every upload?',
                a: 'No. You can run standalone research analyses at any time, or optionally link analyses to a pseudonymous patient identifier to track longitudinal studies.',
                open: false,
              },
            ].map((item) => (
              <details
                key={item.q}
                className="bg-surface-card border border-outline rounded-md p-md group"
                open={item.open}
              >
                <summary className="font-title text-title-md text-on-surface cursor-pointer flex items-center justify-between list-none">
                  <span>{item.q}</span>
                  <ChevronDown className="w-5 h-5 text-text-muted group-open:rotate-180 transition-transform" aria-hidden="true" />
                </summary>
                <p className="font-body text-body-sm text-on-surface-variant mt-xs">{item.a}</p>
              </details>
            ))}
          </div>
        </section>

        {/* Final CTA */}
        <section className="max-w-7xl mx-auto px-md sm:px-lg pb-2xl">
          <div className="bg-primary-container/50 border border-primary/20 rounded-md p-xl text-center flex flex-col items-center gap-md">
            <h2 className="font-headline text-headline-lg text-on-surface">
              Ready to inspect explainable chest X-ray AI?
            </h2>
            <p className="font-body text-body-md text-on-surface-variant max-w-xl">
              Create a free individual research account to compare four neural architectures and explore visual attribution methods.
            </p>
            <Link
              to="/auth/create-account"
              className="inline-flex items-center justify-center gap-xs min-h-[44px] px-lg py-sm rounded-sm bg-primary text-on-primary font-label text-label-lg hover:bg-primary-hover focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
            >
              Get Started for Free
            </Link>
          </div>
        </section>
      </main>

      {/* Footer */}
      <footer className="bg-surface-card border-t border-outline py-xl">
        <div className="max-w-7xl mx-auto px-md sm:px-lg flex flex-col md:flex-row items-start md:items-center justify-between gap-lg">
          <div className="flex flex-col gap-micro">
            <span className="font-title text-title-md text-on-surface">
              RadiLens · Explainable AI for chest X-ray analysis
            </span>
            <p className="font-body text-body-sm text-text-muted">
              Research and educational use only. Not a medical device or clinical diagnostic service.
            </p>
          </div>
          <nav aria-label="Footer" className="flex flex-wrap items-center gap-md font-label text-label-md text-on-surface-variant">
            <a href="#about" className="hover:text-primary">Methodology</a>
            <a href="#about" className="hover:text-primary">Privacy</a>
            <a href="#about" className="hover:text-primary">Terms</a>
            <Link to="/auth/sign-in" className="hover:text-primary">Sign In</Link>
          </nav>
        </div>
      </footer>
    </div>
  );
}
