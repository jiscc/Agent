package com.aiagent.llmserving.tools;

import com.fasterxml.jackson.annotation.JsonInclude;

/**
 * Structured result from a tool execution.
 */
@JsonInclude(JsonInclude.Include.NON_NULL)
public class ToolResult {
    private boolean success;
    private Object result;
    private String error;
    private String errorType;
    private String traceback;

    public static ToolResult success(Object result) {
        ToolResult tr = new ToolResult();
        tr.success = true;
        tr.result = result;
        return tr;
    }

    public static ToolResult failure(String error) {
        ToolResult tr = new ToolResult();
        tr.success = false;
        tr.error = error;
        return tr;
    }

    public static ToolResult failure(String error, String errorType, String traceback) {
        ToolResult tr = new ToolResult();
        tr.success = false;
        tr.error = error;
        tr.errorType = errorType;
        tr.traceback = traceback;
        return tr;
    }

    public boolean isSuccess() { return success; }
    public void setSuccess(boolean success) { this.success = success; }

    public Object getResult() { return result; }
    public void setResult(Object result) { this.result = result; }

    public String getError() { return error; }
    public void setError(String error) { this.error = error; }

    public String getErrorType() { return errorType; }
    public void setErrorType(String errorType) { this.errorType = errorType; }

    public String getTraceback() { return traceback; }
    public void setTraceback(String traceback) { this.traceback = traceback; }
}
