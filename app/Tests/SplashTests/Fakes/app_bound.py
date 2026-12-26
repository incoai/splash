# Shared by the fakes: each ends with the process that started it.
import os
import threading
import time


def end_with_app():
    """Ends this process once the app (SPLASH_APP_PID), else its parent, is gone."""
    app = int(os.environ.get("SPLASH_APP_PID") or os.getppid())

    def watch():
        # At 1 the parent was gone before this call.
        while app != 1:
            try:
                os.kill(app, 0)
            except ProcessLookupError:
                break
            except PermissionError:
                pass
            time.sleep(0.5)
        os._exit(0)

    threading.Thread(target=watch, daemon=True).start()
