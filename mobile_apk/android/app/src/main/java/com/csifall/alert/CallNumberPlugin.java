package com.csifall.alert;

import android.Manifest;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.net.Uri;
import android.view.WindowManager;

import androidx.core.app.ActivityCompat;

import com.getcapacitor.JSObject;
import com.getcapacitor.PermissionState;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;
import com.getcapacitor.annotation.Permission;
import com.getcapacitor.annotation.PermissionCallback;

/**
 * Places a real call (Intent.ACTION_CALL), which browsers cannot do from JS.
 * Auto-dial on a fall depends on this: no tap, no app chooser.
 */
@CapacitorPlugin(
    name = "CallNumber",
    permissions = {
        @Permission(
            alias = "callPhone",
            strings = { Manifest.permission.CALL_PHONE }
        )
    }
)
public class CallNumberPlugin extends Plugin {

    private static final int CALL_PHONE_REQUEST = 4242;

    /**
     * Ask for CALL_PHONE when the app opens. Asking only at fall time puts a
     * system dialog on top of the alarm, and a missed grant sends the page
     * down its tel: fallback (dialer, green button) instead of dialing.
     */
    @Override
    public void load() {
        if (getPermissionState("callPhone") == PermissionState.GRANTED) return;
        getActivity().getWindow().getDecorView().post(() ->
            ActivityCompat.requestPermissions(getActivity(),
                new String[] { Manifest.permission.CALL_PHONE }, CALL_PHONE_REQUEST));
    }

    /**
     * The page falls back to location.href = "tel:..." when the plugin rejects.
     * That silently degrades to Capacitor's ACTION_VIEW (the dialer), so dial
     * for real here instead. Returning null keeps the default dialer if there
     * is no grant or no phone app.
     */
    @Override
    public Boolean shouldOverrideLoad(Uri url) {
        if (!"tel".equals(url.getScheme())) return null;
        try {
            getActivity().startActivity(new Intent(Intent.ACTION_CALL,
                Uri.fromParts("tel", url.getSchemeSpecificPart(), null)));
            return true;
        } catch (SecurityException | ActivityNotFoundException e) {
            return null;
        }
    }

    @PluginMethod
    public void callNumber(PluginCall call) {
        String number = call.getString("number", "").trim();
        if (number.isEmpty()) {
            call.reject("No number given");
            return;
        }
        if (getPermissionState("callPhone") != PermissionState.GRANTED) {
            requestPermissionForAlias("callPhone", call, "permissionCallback");
            return;
        }
        dial(call, number);
    }

    @PluginMethod
    public void checkPermission(PluginCall call) {
        JSObject ret = new JSObject();
        ret.put("granted", getPermissionState("callPhone") == PermissionState.GRANTED);
        call.resolve(ret);
    }

    @PluginMethod
    public void requestPermission(PluginCall call) {
        if (getPermissionState("callPhone") == PermissionState.GRANTED) {
            JSObject ret = new JSObject();
            ret.put("granted", true);
            call.resolve(ret);
            return;
        }
        requestPermissionForAlias("callPhone", call, "permissionCallback");
    }

    @PluginMethod
    public void keepScreenOn(PluginCall call) {
        getActivity().runOnUiThread(() -> getActivity().getWindow()
            .addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON));
        call.resolve();
    }

    /** Shared by callNumber (dial after grant) and requestPermission (just report). */
    @PermissionCallback
    private void permissionCallback(PluginCall call) {
        boolean granted = getPermissionState("callPhone") == PermissionState.GRANTED;
        String number = call.getString("number", "");
        if (number == null || number.trim().isEmpty()) {
            JSObject ret = new JSObject();
            ret.put("granted", granted);
            call.resolve(ret);
            return;
        }
        if (!granted) {
            call.reject("Phone permission denied");
            return;
        }
        dial(call, number.trim());
    }

    private void dial(PluginCall call, String number) {
        try {
            Intent intent = new Intent(Intent.ACTION_CALL,
                Uri.fromParts("tel", number, null));
            getActivity().startActivity(intent);
            call.resolve();
        } catch (SecurityException e) {
            call.reject("Phone permission denied", e);
        } catch (ActivityNotFoundException e) {
            call.reject("No phone app on this device", e);
        }
    }
}
