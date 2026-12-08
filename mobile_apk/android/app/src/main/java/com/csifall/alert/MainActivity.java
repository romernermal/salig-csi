package com.csifall.alert;

import android.os.Bundle;
import android.view.KeyEvent;
import android.webkit.WebView;

import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {
    @Override
    public void onCreate(Bundle savedInstanceState) {
        registerPlugin(CallNumberPlugin.class);
        super.onCreate(savedInstanceState);
    }

    /**
     * While the slide-remote overlay is open (#remote), the volume rocker is
     * a presentation clicker instead of a media-volume key. Everywhere else
     * it keeps its normal Android behaviour.
     */
    @Override
    public boolean dispatchKeyEvent(KeyEvent event) {
        int code = event.getKeyCode();
        if (code == KeyEvent.KEYCODE_VOLUME_UP || code == KeyEvent.KEYCODE_VOLUME_DOWN) {
            WebView web = getBridge() == null ? null : getBridge().getWebView();
            String url = web == null ? null : web.getUrl();
            if (url != null && url.contains("#remote")) {
                if (event.getAction() == KeyEvent.ACTION_DOWN && event.getRepeatCount() == 0) {
                    String dir = code == KeyEvent.KEYCODE_VOLUME_UP ? "next" : "prev";
                    web.evaluateJavascript(
                            "window.csiRemote&&window.csiRemote('" + dir + "')", null);
                }
                return true;  // consume down and up: do not change media volume
            }
        }
        return super.dispatchKeyEvent(event);
    }
}
