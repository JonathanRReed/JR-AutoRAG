# Checking the endpoint by hand

Most people use curl to check the endpoint before they open a ticket. curl prints the response body, so a blank screen means the server answered with nothing.

If the request hangs, curl is still waiting for the server. Press Ctrl-C and try again with a timeout.
