export type LiveConnection = { readonly readyState: number; close: () => void }

/** Reconnect transport only. Never resend moves after an uncertain response. */
export function openLiveConnection(
  url: string,
  onMessage: (message: MessageEvent<string>) => void,
  onState: (live: boolean) => void,
): LiveConnection {
  let socket: WebSocket
  let closed = false
  let retry: ReturnType<typeof setTimeout> | undefined
  let heartbeat: ReturnType<typeof setInterval> | undefined
  let attempt = 0
  let lastMessage = Date.now()

  function connect() {
    if (closed) return
    socket = new WebSocket(url)
    const current = socket
    current.onopen = () => {
      if (closed || current !== socket) return
      attempt = 0
      lastMessage = Date.now()
      onState(true)
      heartbeat = setInterval(() => {
        if (Date.now() - lastMessage > 25000) current.close()
        else if (current.readyState === 1) current.send(JSON.stringify({ type: 'ping' }))
      }, 10000)
    }
    current.onmessage = (message) => {
      if (closed || current !== socket) return
      lastMessage = Date.now()
      onMessage(message)
    }
    current.onerror = () => {
      if (current === socket && !closed) onState(false)
    }
    current.onclose = () => {
      if (current !== socket) return
      clearInterval(heartbeat)
      if (closed) return
      onState(false)
      retry = setTimeout(connect, Math.min(8000, 750 * 2 ** attempt++))
    }
  }
  connect()
  return {
    get readyState() { return closed ? 3 : socket.readyState },
    close() {
      closed = true
      clearTimeout(retry)
      clearInterval(heartbeat)
      socket.close()
    },
  }
}
