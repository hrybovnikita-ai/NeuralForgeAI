import {
  Activity,
  Boxes,
  BrainCircuit,
  ChartNoAxesCombined,
  ChevronLeft,
  ChevronRight,
  Clock3,
  Cpu,
  Database,
  Gauge,
  Layers3,
  Library,
  MessageSquareText,
  PanelLeftClose,
  PanelLeftOpen,
  Play,
  ScanEye,
  Search as SearchIcon,
  Settings2,
  ShieldCheck,
  Sparkles,
  X,
} from 'lucide-react'

import { motion } from 'framer-motion'
import type { LucideIcon } from 'lucide-react'
import type { PageId } from '../types'

// ==========================================
// SIDEBAR PROPS
// ==========================================

interface SidebarProps {
  activePage: PageId
  collapsed: boolean
  mobileOpen: boolean
  onNavigate: (page: PageId) => void
  onToggle: () => void
  onCloseMobile: () => void
}

interface NavigationItem {
  id: PageId
  label: string
  icon: LucideIcon
}

// ==========================================
// NAVIGATION
// ==========================================

const navigation: {
  label: string
  items: NavigationItem[]
}[] = [
  {
    label: 'WORKSPACE',
    items: [
      {
        id: 'overview',
        label: 'Overview',
        icon: Gauge,
      },
      {
        id: 'chat-studio',
        label: 'AI Chat Studio',
        icon: MessageSquareText,
      },
      {
        id: 'inference',
        label: 'Inference',
        icon: Cpu,
      },
      {
        id: 'knowledge',
        label: 'Knowledge Base',
        icon: Library,
      },
      {
        id: 'datasets',
        label: 'Datasets',
        icon: Database,
      },
      {
        id: 'model-studio',
        label: 'AI Model Studio',
        icon: Sparkles,
      },
      {
        id: 'training-studio',
        label: 'Training Studio',
        icon: Play,
      },
      {
        id: 'playground',
        label: 'Prediction Playground',
        icon: Activity,
      },
      {
        id: 'vision-studio',
        label: 'Vision Studio',
        icon: ScanEye,
      },
    ],
  },

  {
    label: 'OPERATIONS',
    items: [
      {
        id: 'registry',
        label: 'Model Registry',
        icon: Boxes,
      },
      {
        id: 'history',
        label: 'Training History',
        icon: Clock3,
      },
      {
        id: 'training-recovery',
        label: 'Training Recovery',
        icon: ShieldCheck,
      },
      {
        id: 'training-monitor',
        label: 'Training Monitor',
        icon: Activity,
      },
      {
        id: 'evaluation',
        label: 'Model Evaluation',
        icon: ChartNoAxesCombined,
      },
      {
        id: 'rag-evaluation',
        label: 'RAG Evaluation',
        icon: SearchIcon,
      },
      {
        id: 'network',
        label: 'Neural Network',
        icon: BrainCircuit,
      },
    ],
  },

  {
    label: 'PLATFORM',
    items: [
      {
        id: 'health',
        label: 'System Health',
        icon: ChartNoAxesCombined,
      },
      {
        id: 'settings',
        label: 'Settings',
        icon: Settings2,
      },
    ],
  },
]

// ==========================================
// SIDEBAR COMPONENT
// ==========================================

export function Sidebar({
  activePage,
  collapsed,
  mobileOpen,
  onNavigate,
  onToggle,
  onCloseMobile,
}: SidebarProps) {
  return (
    <>
      {mobileOpen && (
        <button
          aria-label="Close navigation"
          className="sidebar-backdrop"
          onClick={onCloseMobile}
          type="button"
        />
      )}

      <motion.aside
        animate={{ width: collapsed ? 82 : 256 }}
        className={`sidebar${collapsed ? ' is-collapsed' : ''}${mobileOpen ? ' is-mobile-open' : ''}`}
        initial={false}
        transition={{
          duration: 0.22,
          ease: 'easeInOut',
        }}
      >
        {/* BRAND */}

        <div className="sidebar-brand">
          <div className="brand-mark">
            <BrainCircuit
              aria-hidden="true"
              size={21}
            />
          </div>

          <div className="brand-copy">
            <span className="brand-name">
              NeuralForge
            </span>

            <span className="brand-edition">
              AI ENGINEERING
            </span>
          </div>

          <button
            aria-label="Close navigation"
            className="icon-button mobile-close"
            onClick={onCloseMobile}
            type="button"
          >
            <X size={18} />
          </button>
        </div>

        {/* COLLAPSE TOGGLE */}

        <button
          aria-label={
            collapsed
              ? 'Expand sidebar'
              : 'Collapse sidebar'
          }
          className="collapse-toggle"
          onClick={onToggle}
          type="button"
        >
          {collapsed ? (
            <PanelLeftOpen size={17} />
          ) : (
            <PanelLeftClose size={17} />
          )}

          {!collapsed && (
            <span>Collapse menu</span>
          )}

          {!collapsed && (
            <ChevronLeft
              className="collapse-chevron"
              size={14}
            />
          )}

          {collapsed && (
            <ChevronRight size={14} />
          )}
        </button>

        {/* MAIN NAVIGATION */}

        <nav
          aria-label="Main navigation"
          className="sidebar-nav"
        >
          {navigation.map((group) => (
            <div
              className="nav-group"
              key={group.label}
            >
              {!collapsed && (
                <p className="nav-group-title">
                  {group.label}
                </p>
              )}

              {group.items.map(
                ({ id, label, icon: Icon }) => (
                  <button
                    aria-current={
                      activePage === id
                        ? 'page'
                        : undefined
                    }
                    aria-label={label}
                    className={`nav-item${activePage === id ? ' is-active' : ''}`}
                    key={id}
                    onClick={() => {
                      onNavigate(id)
                      onCloseMobile()
                    }}
                    title={
                      collapsed ? label : undefined
                    }
                    type="button"
                  >
                    <Icon
                      aria-hidden="true"
                      size={18}
                      strokeWidth={1.8}
                    />

                    {!collapsed && (
                      <span>{label}</span>
                    )}

                    {!collapsed &&
                      activePage === id && (
                        <motion.span
                          className="nav-active-mark"
                          layoutId="nav-active-mark"
                        />
                      )}
                  </button>
                ),
              )}
            </div>
          ))}
        </nav>

        {/* FOOTER */}

        <div className="sidebar-footer">
          <div className="sidebar-footer-icon">
            <Layers3 size={17} />
          </div>

          {!collapsed && (
            <div>
              <span className="footer-title">
                Local workspace
              </span>

              <span className="footer-subtitle">
                Models stay on this machine
              </span>
            </div>
          )}
        </div>
      </motion.aside>
    </>
  )
}
