# Event handlers in the old template

The template logs when it is ready:

<script>console.log("ready")</script>

Buttons call the save function directly: <button onclick="save()">Save</button>

Broken images fall back to a placeholder: <img src="cover.png" onerror="fallback(this)">

The menu link does nothing by itself: <a href="javascript:void(0)">Menu</a>

In the React version the handler is a prop: <button onClick={handleSave}>Save</button>
