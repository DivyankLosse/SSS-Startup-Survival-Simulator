export type Action =
  | 'increase_marketing'
  | 'hire_engineer'
  | 'improve_product'
  | 'reduce_costs'
  | 'pivot_market'
  | 'raise_funding'
  | 'analyze_market'
  | 'refactor_code'
  | 'do_nothing'

export interface StartupState {
  cash: number
  users: number
  revenue: number
  growth_rate: number
  burn_rate: number
  churn_rate: number
  product_quality: number
  market_demand: number
  morale: number
  time_step: number
}

export interface StepResult {
  state: StartupState
  reward: number
  done: boolean
  info: {
    action: Action
    reason?: string
    net_users?: number
  }
}

export interface Score {
  score: number
}

export class ApiError extends Error {
  status: number

  constructor(message: string, status: number) {
    super(message)
    this.status = status
  }
}

const SESSION_KEY = 'sss-session-id'

export function savedSessionId(): string | null {
  return window.sessionStorage.getItem(SESSION_KEY)
}

export function forgetSession(): void {
  window.sessionStorage.removeItem(SESSION_KEY)
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const sessionId = savedSessionId()
  const headers = new Headers(init.headers)
  if (init.body !== undefined) headers.set('Content-Type', 'application/json')
  if (sessionId) headers.set('X-Session-Id', sessionId)

  let response: Response
  try {
    response = await fetch(path, { ...init, headers })
  } catch {
    throw new ApiError('Could not reach the simulator. Check your connection and try again.', 0)
  }

  if (!response.ok) {
    let detail = `The simulator returned an error (${response.status}).`
    try {
      const body = (await response.json()) as { detail?: unknown }
      if (typeof body.detail === 'string') detail = body.detail
    } catch {
      // Keep the generic message when the body is not JSON.
    }
    throw new ApiError(detail, response.status)
  }
  return (await response.json()) as T
}

export async function startRun(): Promise<StartupState> {
  const { session_id } = await request<{ session_id: string }>('/sessions', { method: 'POST' })
  window.sessionStorage.setItem(SESSION_KEY, session_id)
  return request<StartupState>('/reset', { method: 'POST', body: JSON.stringify({}) })
}

export function currentState(): Promise<StartupState> {
  return request<StartupState>('/state')
}

export function takeStep(action: Action): Promise<StepResult> {
  return request<StepResult>('/step', { method: 'POST', body: JSON.stringify({ action }) })
}

export function grade(task: 'survival' | 'growth' | 'scaling'): Promise<Score> {
  return request<Score>(`/grader?task_name=${task}`)
}
