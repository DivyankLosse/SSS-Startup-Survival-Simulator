import { useEffect, useState } from 'react'
import {
  ApiError,
  type Action,
  type StartupState,
  type StepResult,
  currentState,
  forgetSession,
  grade,
  savedSessionId,
  startRun,
  takeStep,
} from './api'
import { NumberTicker } from './components/ui/number-ticker'

const START_CASH = 50_000
const SURVIVAL_CASH_LINE = 5_000
const MAX_STEPS = 50

const ACTIONS: { id: Action; label: string; effect: string }[] = [
  { id: 'increase_marketing', label: 'Increase marketing', effect: 'More growth and demand, higher burn.' },
  { id: 'hire_engineer', label: 'Hire engineer', effect: 'Better product quality, much higher burn, adds hidden tech debt.' },
  { id: 'improve_product', label: 'Improve product', effect: 'Better quality, lower churn, better morale.' },
  { id: 'reduce_costs', label: 'Reduce costs', effect: 'Lower burn, slower growth, lower morale.' },
  { id: 'pivot_market', label: 'Pivot market', effect: 'Random shift in demand. Higher risk, higher churn.' },
  { id: 'raise_funding', label: 'Raise funding', effect: 'Chance of $30,000, better with quality and users.' },
  { id: 'analyze_market', label: 'Analyze market', effect: 'Costs $1,000. Gives noisy demand and churn estimates.' },
  { id: 'refactor_code', label: 'Refactor code', effect: 'Costs $2,500. Reduces tech debt.' },
  { id: 'do_nothing', label: 'Do nothing', effect: 'Lower morale. Costs nothing.' },
]

const ACTION_LABEL = Object.fromEntries(ACTIONS.map((a) => [a.id, a.label])) as Record<Action, string>

const REASONS: Record<string, string> = {
  bankrupt: 'The company ran out of cash.',
  reached_10000_users: 'The company reached 10,000 users.',
  timeout: `The run reached the ${MAX_STEPS}-step limit.`,
}

const money = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: 0 })
const count = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 })
const percent = (value: number) => `${(value * 100).toFixed(1)}%`

interface LogEntry {
  step: number
  action: Action
  cashDelta: number
  userDelta: number
}

interface Scores {
  survival: number
  growth: number
  scaling: number
}

function usePrefersReducedMotion(): boolean {
  const query = '(prefers-reduced-motion: reduce)'
  const [reduced, setReduced] = useState(() => window.matchMedia(query).matches)
  useEffect(() => {
    const media = window.matchMedia(query)
    const onChange = () => setReduced(media.matches)
    media.addEventListener('change', onChange)
    return () => media.removeEventListener('change', onChange)
  }, [])
  return reduced
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : 'Something went wrong. Try again.'
}

function isExpired(error: unknown): boolean {
  return error instanceof ApiError && error.status === 404
}

export default function App() {
  const reducedMotion = usePrefersReducedMotion()
  const [state, setState] = useState<StartupState | null>(null)
  const [loading, setLoading] = useState(() => savedSessionId() !== null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [log, setLog] = useState<LogEntry[]>([])
  const [endReason, setEndReason] = useState<string | null>(null)
  const [scores, setScores] = useState<Scores | null>(null)

  useEffect(() => {
    if (savedSessionId() === null) return
    let cancelled = false
    currentState()
      .then((next) => {
        if (!cancelled) setState(next)
      })
      .catch((err: unknown) => {
        if (cancelled) return
        if (isExpired(err)) {
          forgetSession()
          setNotice('Your run is no longer available. It expires after 30 minutes without activity, and it is lost if the server restarts. Start a new one.')
        } else {
          setError(errorText(err))
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [])

  async function begin() {
    setBusy(true)
    setError(null)
    setNotice(null)
    try {
      const first = await startRun()
      setState(first)
      setLog([])
      setEndReason(null)
      setScores(null)
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(false)
    }
  }

  async function act(action: Action) {
    if (!state || busy || endReason) return
    setBusy(true)
    setError(null)
    try {
      const result: StepResult = await takeStep(action)
      setState(result.state)
      setLog((entries) => [
        ...entries,
        {
          step: result.state.time_step,
          action,
          cashDelta: result.state.cash - state.cash,
          userDelta: result.state.users - state.users,
        },
      ])
      if (result.done) {
        setEndReason(REASONS[result.info.reason ?? ''] ?? 'The run has ended.')
      }
    } catch (err) {
      if (isExpired(err)) {
        forgetSession()
        setState(null)
        setNotice('Your run is no longer available. It expires after 30 minutes without activity, and it is lost if the server restarts. Start a new one.')
      } else {
        setError(errorText(err))
      }
    } finally {
      setBusy(false)
    }
  }

  async function checkScores() {
    setBusy(true)
    setError(null)
    try {
      const [survival, growth, scaling] = await Promise.all([
        grade('survival'),
        grade('growth'),
        grade('scaling'),
      ])
      setScores({ survival: survival.score, growth: growth.score, scaling: scaling.score })
    } catch (err) {
      if (isExpired(err)) {
        forgetSession()
        setState(null)
        setNotice('Your run is no longer available. It expires after 30 minutes without activity, and it is lost if the server restarts. Start a new one.')
      } else {
        setError(errorText(err))
      }
    } finally {
      setBusy(false)
    }
  }

  if (loading) {
    return (
      <Shell>
        <p role="status" className="muted">Loading your run…</p>
      </Shell>
    )
  }

  if (!state) {
    return (
      <Shell>
        <section className="empty" aria-labelledby="empty-title">
          <h2 id="empty-title">No run in progress</h2>
          <p>
            You start with $50,000, 100 users and a $4,500 monthly burn. Each step is one month. The run
            ends when cash hits zero, you reach 10,000 users, or after {MAX_STEPS} steps.
          </p>
          {notice && <p className="notice" role="status">{notice}</p>}
          {error && <p className="error" role="alert">{error}</p>}
          <button type="button" className="primary" onClick={begin} disabled={busy}>
            {busy ? 'Starting…' : 'Start a run'}
          </button>
        </section>
      </Shell>
    )
  }

  const cashFraction = Math.max(0, Math.min(1, state.cash / START_CASH))
  const lowCash = state.cash < SURVIVAL_CASH_LINE

  return (
    <Shell>
      <section className="cash" aria-labelledby="cash-title">
        <div className="cash-head">
          <h2 id="cash-title">Cash left</h2>
          <span className="value">
            {reducedMotion ? money.format(state.cash) : <Money value={state.cash} />}
          </span>
        </div>
        <div
          className={lowCash ? 'bar low' : 'bar'}
          role="meter"
          aria-label="Cash left, as a share of starting cash"
          aria-valuemin={0}
          aria-valuemax={START_CASH}
          aria-valuenow={Math.round(state.cash)}
          aria-valuetext={money.format(state.cash)}
        >
          <span style={{ width: `${cashFraction * 100}%` }} />
        </div>
        <p className="muted small">
          Step {state.time_step} of {MAX_STEPS}. Below $5,000 the survival score marks the run as at risk.
        </p>
      </section>

      <div className="layout">
        <section className="metrics" aria-labelledby="metrics-title">
          <h2 id="metrics-title">Company</h2>
          <dl>
            <Row label="Users" value={count.format(state.users)} />
            <Row label="Revenue this step" value={money.format(state.revenue)} />
            <Row label="Burn per step" value={money.format(state.burn_rate)} />
            <Row label="Churn (estimate)" value={percent(state.churn_rate)} />
            <Row label="Market demand (estimate)" value={percent(state.market_demand)} />
            <Row label="Product quality" value={percent(state.product_quality)} />
            <Row label="Morale" value={percent(state.morale)} />
          </dl>
        </section>

        <section className="decide" aria-labelledby="decide-title">
          <h2 id="decide-title">Choose this month&apos;s action</h2>
          {endReason && (
            <p className="ended" role="status">
              {endReason} Start a new run to play again.
            </p>
          )}
          <ul className="actions">
            {ACTIONS.map((action) => (
              <li key={action.id}>
                <button
                  type="button"
                  onClick={() => act(action.id)}
                  disabled={busy || endReason !== null}
                  aria-describedby={`effect-${action.id}`}
                >
                  <span className="label">{action.label}</span>
                  <span id={`effect-${action.id}`} className="effect">
                    {action.effect}
                  </span>
                </button>
              </li>
            ))}
          </ul>
          {busy && <p className="muted small" role="status">Working…</p>}
          {error && <p className="error" role="alert">{error}</p>}
        </section>

        <section className="log" aria-labelledby="log-title">
          <h2 id="log-title">Steps so far</h2>
          {log.length === 0 ? (
            <p className="muted">No steps yet. Pick an action to see its effect.</p>
          ) : (
            <table>
              <thead>
                <tr>
                  <th scope="col">Step</th>
                  <th scope="col">Action</th>
                  <th scope="col">Cash change</th>
                  <th scope="col">Users change</th>
                </tr>
              </thead>
              <tbody>
                {log
                  .slice()
                  .reverse()
                  .map((entry) => (
                    <tr key={entry.step}>
                      <td>{entry.step}</td>
                      <td>{ACTION_LABEL[entry.action]}</td>
                      <td className={entry.cashDelta < 0 ? 'neg' : 'pos'}>
                        {entry.cashDelta >= 0 ? '+' : '−'}
                        {money.format(Math.abs(entry.cashDelta))}
                      </td>
                      <td className={entry.userDelta < 0 ? 'neg' : 'pos'}>
                        {entry.userDelta >= 0 ? '+' : '−'}
                        {count.format(Math.abs(entry.userDelta))}
                      </td>
                    </tr>
                  ))}
              </tbody>
            </table>
          )}
          <button type="button" onClick={checkScores} disabled={busy}>
            Check scores
          </button>
          {scores && (
            <dl className="scores">
              <Row label="Survival" value={scores.survival.toFixed(3)} />
              <Row label="Growth" value={scores.growth.toFixed(3)} />
              <Row label="Scaling" value={scores.scaling.toFixed(3)} />
            </dl>
          )}
        </section>
      </div>
    </Shell>
  )
}

function Money({ value }: { value: number }) {
  return (
    <>
      <span aria-hidden="true">
        <NumberTicker value={Math.round(value)} decimalPlaces={0} className="ticker" />
      </span>
      <span className="sr-only">{money.format(value)}</span>
    </>
  )
}

function Row({ label, value }: { label: string; value: string }) {
  return (
    <div className="row">
      <dt>{label}</dt>
      <dd>{value}</dd>
    </div>
  )
}

function Shell({ children }: { children: React.ReactNode }) {
  return (
    <main className="shell">
      <header>
        <h1>Startup Survival Simulator</h1>
        <p className="muted">
          A one-company simulation. Each step is one month. Your run is kept in this tab until it expires.
        </p>
      </header>
      {children}
    </main>
  )
}
