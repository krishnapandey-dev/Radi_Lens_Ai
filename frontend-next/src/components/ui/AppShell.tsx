import {
  BarChart3,
  Bell,
  Cpu,
  FileText,
  FlaskConical,
  FolderKanban,
  HelpCircle,
  History,
  LayoutDashboard,
  LogOut,
  Menu,
  PanelLeftClose,
  PanelLeftOpen,
  Plus,
  ScanLine,
  Search,
  Settings,
  X,
} from 'lucide-react';
import { useQuery } from '@tanstack/react-query';
import { useState, type ReactNode } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import { useAuth } from '../../context/AuthContext';
import { usePatientNameMap } from '../../hooks/usePatientNameMap';
import { listBackendNotifications } from '../../services/apiClient';
import { LogoMark } from './LogoMark';

export interface BreadcrumbItem {
  label: string;
  to?: string;
}

interface NavItem {
  label: string;
  to: string;
  icon: typeof LayoutDashboard;
  badge?: string;
}

const NAV_ITEMS: NavItem[] = [
  { label: 'Overview', to: '/dashboard', icon: LayoutDashboard },
  { label: 'X-ray Analysis', to: '/studio/upload', icon: ScanLine },
  { label: 'Patients', to: '/patients', icon: FolderKanban },
  { label: 'Analysis History', to: '/history', icon: History },
  { label: 'Analysis Reports', to: '/reports', icon: FileText },
  { label: 'Analytics', to: '/analytics', icon: BarChart3 },
  { label: 'Model Library', to: '/models', icon: Cpu },
  { label: 'Notifications', to: '/notifications', icon: Bell },
  { label: 'Settings', to: '/settings', icon: Settings },
  { label: 'Help & Docs', to: '/help', icon: HelpCircle },
];

export function AppShell({
  breadcrumbs,
  children,
}: {
  breadcrumbs: BreadcrumbItem[];
  children: ReactNode;
}) {
  const { pathname } = useLocation();
  const navigate = useNavigate();
  const { user, profile, signOut } = useAuth();
  const { patients } = usePatientNameMap();
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');

  const notifQuery = useQuery({
    queryKey: ['notifications', user?.id, 'badge'],
    queryFn: ({ signal }) => listBackendNotifications({ limit: 1, offset: 0, signal }),
    enabled: Boolean(user?.id),
    staleTime: 30_000,
  });

  const unreadCount = notifQuery.data?.unread_count ?? 0;
  const displayName = profile?.display_name || profile?.email || 'Researcher';
  const initials =
    displayName
      .replace(/^Dr\.\s*/i, '')
      .split(/\s+/)
      .filter(Boolean)
      .slice(0, 2)
      .map((part) => part[0]?.toUpperCase() ?? '')
      .join('') || 'RL';

  const handleSignOut = async () => {
    await signOut();
    navigate('/auth/sign-in');
  };

  const isNavActive = (item: NavItem) => {
    if (item.to === '/dashboard') return pathname === '/dashboard';
    if (item.to === '/studio/upload') {
      return pathname.startsWith('/studio') || pathname.startsWith('/results');
    }
    return pathname === item.to || pathname.startsWith(`${item.to}/`);
  };

  const handleSearchSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const raw = searchQuery.trim();
    const q = raw.toUpperCase();
    if (!raw) return;
    if (q.startsWith('ANL-') || q.startsWith('ANL_')) {
      navigate(`/results/${encodeURIComponent(raw)}`);
    } else if (q.startsWith('PT-')) {
      navigate(`/patients/${encodeURIComponent(q)}`);
    } else if (q.startsWith('RPT-') || q.startsWith('RPT_')) {
      navigate(`/reports/${encodeURIComponent(raw)}/preview`);
    } else {
      const lower = raw.toLowerCase();
      const matchedPatients = patients.filter(
        (p) => (p.full_name ?? '').toLowerCase().includes(lower) || p.patient_id.toLowerCase().includes(lower),
      );
      if (matchedPatients.length === 1) {
        navigate(`/patients/${encodeURIComponent(matchedPatients[0].patient_id)}`);
      } else if (matchedPatients.length > 1) {
        navigate(`/patients?q=${encodeURIComponent(raw)}`);
      } else {
        navigate(`/history?q=${encodeURIComponent(raw)}`);
      }
    }
  };

  return (
    <div className="min-h-screen bg-surface text-on-surface flex">
      {/* Mobile Sidebar Backdrop */}
      {mobileOpen && (
        <div
          className="fixed inset-0 z-40 bg-on-surface/40 lg:hidden"
          onClick={() => setMobileOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Left Sidebar Shell */}
      <aside
        className={`fixed lg:sticky top-0 left-0 z-50 h-screen bg-surface-card border-r border-outline flex flex-col justify-between transition-all duration-surface-enter shrink-0 ${
          collapsed ? 'lg:w-16' : 'lg:w-60'
        } w-60 ${mobileOpen ? 'translate-x-0' : '-translate-x-full lg:translate-x-0'}`}
      >
        <div className="flex flex-col gap-md p-md overflow-y-auto">
          {/* Brand + Collapse Toggle */}
          <div className="flex items-center justify-between gap-xs">
            <Link
              to="/dashboard"
              className="flex items-center gap-xs focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary rounded-sm min-w-0"
              onClick={() => setMobileOpen(false)}
            >
              <LogoMark size={28} />
              {!collapsed && (
                <span className="font-title text-title-lg text-on-surface truncate">RadiLens</span>
              )}
            </Link>
            <button
              type="button"
              aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
              onClick={() => setCollapsed((c) => !c)}
              className="hidden lg:inline-flex items-center justify-center w-8 h-8 rounded-sm text-text-muted hover:bg-surface-muted hover:text-on-surface focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
            >
              {collapsed ? (
                <PanelLeftOpen className="w-[18px] h-[18px]" aria-hidden="true" />
              ) : (
                <PanelLeftClose className="w-[18px] h-[18px]" aria-hidden="true" />
              )}
            </button>
            <button
              type="button"
              aria-label="Close navigation menu"
              onClick={() => setMobileOpen(false)}
              className="lg:hidden inline-flex items-center justify-center w-8 h-8 rounded-sm text-text-muted hover:bg-surface-muted"
            >
              <X className="w-[18px] h-[18px]" aria-hidden="true" />
            </button>
          </div>

          {/* Primary CTA */}
          <Link
            to="/studio/upload"
            onClick={() => setMobileOpen(false)}
            title="New Analysis"
            className="inline-flex items-center justify-center gap-xs min-h-[40px] px-sm py-xs rounded-sm bg-primary text-on-primary font-label text-label-lg hover:bg-primary-hover focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary transition-colors duration-state-change"
          >
            <Plus className="w-[18px] h-[18px] shrink-0" aria-hidden="true" />
            {!collapsed && <span>New Analysis</span>}
          </Link>

          {/* Navigation Links */}
          <nav aria-label="Application" className="flex flex-col gap-micro">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const active = isNavActive(item);
              return (
                <Link
                  key={item.to}
                  to={item.to}
                  onClick={() => setMobileOpen(false)}
                  aria-current={active ? 'page' : undefined}
                  title={collapsed ? item.label : undefined}
                  className={`flex items-center justify-between gap-sm px-sm py-xs rounded-sm font-label text-label-lg transition-colors duration-state-change ${
                    active
                      ? 'bg-primary-container text-on-primary-container'
                      : 'text-on-surface-variant hover:bg-surface-muted hover:text-on-surface'
                  }`}
                >
                  <span className="flex items-center gap-sm min-w-0">
                    <Icon className="w-[18px] h-[18px] shrink-0" aria-hidden="true" />
                    {!collapsed && <span className="truncate">{item.label}</span>}
                  </span>
                  {!collapsed && item.to === '/notifications' && unreadCount > 0 && (
                    <span className="inline-flex items-center justify-center min-w-[20px] h-5 px-micro rounded-full bg-primary text-on-primary font-label text-label-md tabular-nums">
                      {unreadCount}
                    </span>
                  )}
                </Link>
              );
            })}

            {import.meta.env.DEV && !collapsed && (
              <Link
                to="/dev/preview"
                onClick={() => setMobileOpen(false)}
                className="mt-xs flex items-center gap-xs px-sm py-xs rounded-sm border border-dashed border-outline-strong text-text-muted hover:text-primary hover:border-primary font-label text-label-md"
              >
                <FlaskConical className="w-4 h-4 shrink-0" aria-hidden="true" />
                <span>Dev Layout Preview</span>
              </Link>
            )}
          </nav>
        </div>

        {/* Account Footer */}
        <div className="p-md border-t border-outline">
          <div className="flex items-center justify-between gap-xs">
            <div className="flex items-center gap-xs min-w-0">
              <div className="w-8 h-8 rounded-full bg-primary-container text-on-primary-container flex items-center justify-center font-label text-label-md shrink-0">
                {initials}
              </div>
              {!collapsed && (
                <div className="min-w-0">
                  <p className="font-label text-label-md text-on-surface truncate">
                    {displayName}
                  </p>
                  <p className="font-body text-body-sm text-text-muted truncate">
                    {profile?.is_reviewer ? 'Authorized Reviewer' : 'Researcher'}
                  </p>
                </div>
              )}
            </div>
            {!collapsed && (
              <button
                type="button"
                onClick={handleSignOut}
                aria-label="Sign out"
                className="p-micro rounded-sm text-text-muted hover:bg-surface-muted hover:text-on-surface"
              >
                <LogOut className="w-[18px] h-[18px]" aria-hidden="true" />
              </button>
            )}
          </div>
        </div>
      </aside>

      {/* Main Workspace Column */}
      <div className="flex-1 min-w-0 flex flex-col">
        <header className="sticky top-0 z-30 h-16 bg-surface-card border-b border-outline px-md lg:px-lg flex items-center justify-between gap-md">
          <div className="flex items-center gap-sm min-w-0">
            <button
              type="button"
              aria-label="Open navigation menu"
              onClick={() => setMobileOpen(true)}
              className="lg:hidden inline-flex items-center justify-center w-10 h-10 rounded-sm border border-outline text-on-surface hover:bg-surface-muted"
            >
              <Menu className="w-5 h-5" aria-hidden="true" />
            </button>
            <nav aria-label="Breadcrumb" className="flex items-center gap-micro font-label text-label-md text-text-muted min-w-0">
              {breadcrumbs.map((bc, idx) => {
                const isLast = idx === breadcrumbs.length - 1;
                return (
                  <span key={`${bc.label}-${idx}`} className="flex items-center gap-micro min-w-0">
                    {idx > 0 && <span aria-hidden="true">/</span>}
                    {bc.to && !isLast ? (
                      <Link to={bc.to} className="hover:text-primary truncate hidden sm:inline">
                        {bc.label}
                      </Link>
                    ) : (
                      <span className={`${isLast ? 'text-on-surface font-semibold' : 'hidden sm:inline'} truncate`}>
                        {bc.label}
                      </span>
                    )}
                  </span>
                );
              })}
            </nav>
          </div>

          <div className="flex items-center gap-sm shrink-0">
            <form onSubmit={handleSearchSubmit} className="hidden md:flex relative items-center w-64">
              <Search
                className="w-4 h-4 text-text-muted absolute left-sm pointer-events-none"
                aria-hidden="true"
              />
              <input
                type="search"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search analyses or patients…"
                aria-label="Search analyses or patients"
                className="w-full min-h-[36px] pl-xl pr-sm py-micro rounded-sm bg-surface text-on-surface border border-outline placeholder:text-text-muted focus:border-primary focus:ring-2 focus:ring-primary/20 focus:outline-none text-body-sm"
              />
            </form>

            <span className="hidden sm:inline-flex items-center gap-micro px-xs py-micro rounded-full bg-primary-container text-on-primary-container font-label text-label-md">
              <FlaskConical className="w-3.5 h-3.5" aria-hidden="true" />
              Research Use Only
            </span>

            <Link
              to="/notifications"
              aria-label={`Notifications (${unreadCount} unread)`}
              className="relative inline-flex items-center justify-center w-9 h-9 rounded-sm border border-outline bg-surface-card text-on-surface-variant hover:bg-surface-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
            >
              <Bell className="w-[18px] h-[18px]" aria-hidden="true" />
              {unreadCount > 0 && (
                <span className="absolute top-1.5 right-1.5 w-2 h-2 rounded-full bg-error" aria-hidden="true" />
              )}
            </Link>

            <Link
              to="/settings"
              aria-label="Account settings"
              className="inline-flex items-center justify-center w-9 h-9 rounded-full bg-primary-container text-on-primary-container font-label text-label-md hover:ring-2 hover:ring-primary/30 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
            >
              {initials}
            </Link>
          </div>
        </header>

        <main className="flex-1 p-md lg:p-lg max-w-7xl w-full mx-auto flex flex-col gap-lg">
          {children}
        </main>
      </div>
    </div>
  );
}
