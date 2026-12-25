import { spawn, type ChildProcess } from 'node:child_process'
import { fileURLToPath } from 'node:url'

export type SpawnDashboardOptions = {
  port?: number
  runsDir?: string
  startupTimeoutMs?: number
  entryPath?: string
  onWarning?: (message: string) => void
}

export type DashboardChildHandle = {
  url: string
  port: number
  pid: number
  close(): Promise<void>
}

const defaultEntryPath = fileURLToPath(new URL('./main.ts', import.meta.url))

function terminateChild(child: ChildProcess, timeoutMs = 2000): Promise<void> {
  if (child.exitCode !== null || child.signalCode !== null) {
    return Promise.resolve()
  }
  return new Promise<void>((resolve) => {
    let settled = false
    const done = () => {
      if (settled) return
      settled = true
      clearTimeout(killTimer)
      resolve()
    }
    child.once('exit', done)
    child.once('error', done)
    const killTimer = setTimeout(() => {
      if (child.exitCode === null && child.signalCode === null) {
        try {
          child.kill('SIGKILL')
        } catch {
          // Process already gone.
        }
      }
      done()
    }, timeoutMs)
    killTimer.unref()
    try {
      child.kill('SIGTERM')
    } catch {
      done()
    }
  })
}

/**
 * Spawns the standalone dashboard server in an isolated child process.
 * Never throws or blocks the robot Agent if the port is occupied or the child fails;
 * logs a warning and returns `undefined` instead.
 */
export async function spawnDashboardChild(
  options: SpawnDashboardOptions = {},
): Promise<DashboardChildHandle | undefined> {
  const warn = options.onWarning ?? ((msg: string) => console.warn(msg))
  const entryPath = options.entryPath ?? defaultEntryPath
  const startupTimeoutMs = options.startupTimeoutMs ?? 5000

  const args = ['--import', 'tsx', entryPath]
  if (options.port !== undefined) args.push('--port', String(options.port))
  if (options.runsDir !== undefined) args.push('--runs-dir', options.runsDir)

  let child: ChildProcess
  try {
    child = spawn(process.execPath, args, {
      stdio: ['ignore', 'pipe', 'pipe'],
      env: process.env,
    })
  } catch (err) {
    warn(`Dashboard failed to spawn (continuing without UI): ${String(err)}`)
    return undefined
  }

  let stdoutBuf = ''
  let stderrBuf = ''
  let closing = false

  const ready = await new Promise<{ url: string; port: number } | undefined>((resolve) => {
    let settled = false
    const finish = (result: { url: string; port: number } | undefined) => {
      if (settled) return
      settled = true
      clearTimeout(timer)
      child.stdout?.off('data', onStdout)
      child.stderr?.off('data', onStderr)
      child.off('exit', onEarlyExit)
      child.off('error', onEarlyError)
      resolve(result)
    }

    const onStdout = (chunk: Buffer) => {
      stdoutBuf += chunk.toString('utf8')
      const lines = stdoutBuf.split('\n')
      stdoutBuf = lines.pop() ?? ''
      for (const line of lines) {
        const match = line.trim().match(/^Dashboard:\s+(http:\/\/127\.0\.0\.1:(\d+))$/)
        if (match) {
          finish({ url: match[1], port: Number(match[2]) })
          return
        }
      }
    }

    const onStderr = (chunk: Buffer) => {
      if (stderrBuf.length < 4096) stderrBuf += chunk.toString('utf8')
    }

    const onEarlyExit = (code: number | null, signal: NodeJS.Signals | null) => {
      const detail = stderrBuf.trim() || `code=${code} signal=${signal}`
      warn(`Dashboard child exited before ready (continuing without UI): ${detail}`)
      finish(undefined)
    }

    const onEarlyError = (err: Error) => {
      warn(`Dashboard child error (continuing without UI): ${err.message}`)
      finish(undefined)
    }

    const timer = setTimeout(() => {
      warn(`Dashboard child startup timed out after ${startupTimeoutMs}ms (continuing without UI)`)
      void terminateChild(child, 1000)
      finish(undefined)
    }, startupTimeoutMs)
    timer.unref()

    child.stdout?.on('data', onStdout)
    child.stderr?.on('data', onStderr)
    child.once('exit', onEarlyExit)
    child.once('error', onEarlyError)
  })

  if (!ready || !child.pid) {
    await terminateChild(child, 1000)
    return undefined
  }

  // Drain any post-startup output so child pipes never block, and warn on unexpected exit.
  child.stdout?.resume()
  child.stderr?.resume()
  child.once('exit', (code, signal) => {
    if (!closing && (code !== 0 || signal !== null)) {
      warn(`Dashboard child exited unexpectedly (code=${code}, signal=${signal}); robot run continues.`)
    }
  })

  return {
    url: ready.url,
    port: ready.port,
    pid: child.pid,
    async close() {
      closing = true
      await terminateChild(child)
    },
  }
}
