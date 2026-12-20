import { ui } from "./i18n.js";

async function api(path, body, method = "POST", {readTimeout = 30000} = {}) {
  // A stalled read must offer a retry instead of leaving navigation busy forever.
  // Mutations keep their existing lifetime; aborting a save is not a rollback.
  const controller = body === undefined ? new AbortController() : null;
  const timeout = controller ? setTimeout(() => controller.abort(), readTimeout) : null;
  try {
    const response = await fetch(
      "/api/" + path,
      body === undefined
        ? {signal: controller.signal}
        : {
            method,
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
          },
    );
    // A proxy can answer a failed request with HTML or nothing; the status still names the failure.
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw Object.assign(new Error(data.error || ui("Request failed ({status})", {status: response.status})), {code: data.code});
    }
    return await response.json();
  } catch (error) {
    if (controller?.signal.aborted) throw new Error(ui("The server took too long to respond. Please retry."));
    throw error;
  } finally {
    if (timeout !== null) clearTimeout(timeout);
  }
}

export { api };
