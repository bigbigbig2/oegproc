extends Node
# CLI startup synchronization only, based on original multi_renderer.gd
# and publicly reported Material Maker issue #1506. No graph or shader changes.
func _ready() -> void:
	var render = get_node_or_null("/root/mm_renderer")
	if render == null:
		get_tree().quit(20)
		return
	var start = Time.get_ticks_msec()
	while Time.get_ticks_msec() - start <= 30000:
		var lock: Mutex = render.rendering_mutex
		if lock != null and lock.try_lock():
			var ready: bool = render.rendering_device != null and not render.rendering_thread_running
			lock.unlock()
			if ready:
				print("C35_CLI_RENDER_DEVICE_READY ", Time.get_ticks_msec() - start, " ms")
				return
		OS.delay_msec(5)
	printerr("C35_CLI_RENDER_DEVICE_TIMEOUT")
	get_tree().quit(21)
