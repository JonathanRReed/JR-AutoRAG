# Loading plugins

The web client loads plugins on demand:

    const plugin = await import("./plugins/chart.js");
    plugin.render(data);

The Go service lists its dependencies in one block:

import (
	"fmt"
	"net/http"
)

Both forms keep startup fast.
