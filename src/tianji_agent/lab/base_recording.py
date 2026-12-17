"""Freeze Base's renderer/assets and render only archived measured twin frames."""
import base64
import io
import json
from urllib.parse import urlparse

from PIL import Image

BASE = '/api/extensions/jodell.urdf-viewer/v1'


def render_recorded_scenes(directory, recording, packets):
    from playwright.sync_api import sync_playwright

    root = directory / 'videos' / 'base-viewer'
    index = json.loads((root / 'resources.json').read_text(encoding='utf-8'))
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, args=['--use-gl=angle', '--use-angle=swiftshader',
            '--enable-unsafe-swiftshader', '--disable-dev-shm-usage', '--num-raster-threads=1'])
        try:
            page = browser.new_page(viewport={'width': 1280, 'height': 720}, device_scale_factor=1)

            def archived(route):
                parsed = urlparse(route.request.url)
                key = parsed.path + ('?' + parsed.query if parsed.query else '')
                item = index.get(key) or index.get(parsed.path)
                if item is None:
                    route.abort()
                else:
                    route.fulfill(body=(root / item['path']).read_bytes(), content_type=item['content_type'])
            page.route('**/*', archived)
            page.goto(recording['base_renderer']['base_url'] + BASE + '/embed-view?recording=1&appearance=neutral')
            page.wait_for_function('window.baseTwinReady || window.baseTwinError')
            error = page.evaluate('window.baseTwinError')
            if error:
                raise RuntimeError(error)
            previous_packet = None
            image = Image.new("RGB", (1280, 720))
            loaded_scene = False
            for timestamp, packet in packets:
                if packet is previous_packet:
                    yield timestamp, image
                    continue
                page.evaluate('scene => window.setRecordedScene(scene)', packet['base_scene'])
                if not loaded_scene:
                    page.wait_for_load_state('networkidle')
                    loaded_scene = True
                png = page.evaluate('window.renderRecordedFrame()').split(',', 1)[1]
                with Image.open(io.BytesIO(base64.b64decode(png, validate=True))) as decoded:
                    image = decoded.convert('RGB')
                previous_packet = packet
                yield timestamp, image
        finally:
            browser.close()
