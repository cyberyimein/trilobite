import { parseArgs } from 'node:util'
import { DashboardServer } from './server.ts'

function parsePort(raw?: string): number | undefined {
  if (raw === undefined) return undefined
  const value = Number(raw)
  if (!Number.isSafeInteger(value) || value < 0 || value > 65535) {
    throw new Error('Invalid --port')
  }
  return value
}

const { values } = parseArgs({
  allowPositionals: true,
  options: {
    port: { type: 'string' },
    'runs-dir': { type: 'string' },
  },
})

const port = parsePort(values.port)
const runsDir = values['runs-dir']
const server = new DashboardServer({ port, runsDir })
const { url } = await server.start()
process.stdout.write(`Dashboard: ${url}\n`)

await new Promise<void>((resolve) => {
  const shutdown = () => {
    process.off('SIGINT', shutdown)
    process.off('SIGTERM', shutdown)
    resolve()
  }
  process.on('SIGINT', shutdown)
  process.on('SIGTERM', shutdown)
})

await server.close()
process.exit(0)
