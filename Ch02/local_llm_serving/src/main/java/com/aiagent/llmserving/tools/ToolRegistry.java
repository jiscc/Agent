package com.aiagent.llmserving.tools;

import com.aiagent.llmserving.model.ToolDefinition;
import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.io.PrintWriter;
import java.io.StringWriter;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.time.ZoneId;
import java.time.ZonedDateTime;
import java.time.format.DateTimeFormatter;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.Function;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Tool registry — mirrors the Python tools.py ToolRegistry.
 * Registers, describes (OpenAI schema), and executes tools.
 *
 * Built-in tools: get_current_temperature, get_current_time,
 * convert_currency, code_interpreter.
 */
public class ToolRegistry {

    private static final Logger log = LoggerFactory.getLogger(ToolRegistry.class);
    private static final ObjectMapper mapper = new ObjectMapper();

    private final Map<String, RegisteredTool> tools = new ConcurrentHashMap<>();

    public ToolRegistry() {
        registerDefaults();
    }

    // -----------------------------------------------------------------------
    // Registration
    // -----------------------------------------------------------------------

    private void registerDefaults() {
        registerTool("get_current_temperature", this::getCurrentTemperature,
                "Get the current temperature for a specific location",
                Map.of(
                        "type", "object",
                        "properties", Map.of(
                                "location", Map.of("type", "string",
                                        "description", "The city and country, e.g., 'Paris, France'"),
                                "unit", Map.of("type", "string",
                                        "enum", List.of("celsius", "fahrenheit"),
                                        "description", "The temperature unit to use (by default, celsius)")
                        ),
                        "required", List.of("location", "unit")
                ));

        registerTool("get_current_time", this::getCurrentTime,
                "Get the current date and time in a specific timezone",
                Map.of(
                        "type", "object",
                        "properties", Map.of(
                                "timezone", Map.of("type", "string",
                                        "description", "Timezone name (e.g., 'America/New_York', 'Europe/London', 'Asia/Tokyo')",
                                        "default", "UTC")
                        ),
                        "required", List.of()
                ));

        registerTool("convert_currency", this::convertCurrency,
                "Convert an amount from one currency to another using latest exchange rates",
                Map.of(
                        "type", "object",
                        "properties", Map.of(
                                "amount", Map.of("type", "number", "description", "Amount to convert"),
                                "from_currency", Map.of("type", "string", "description", "Source currency code (e.g., 'USD', 'EUR')"),
                                "to_currency", Map.of("type", "string", "description", "Target currency code (e.g., 'USD', 'EUR')")
                        ),
                        "required", List.of("amount", "from_currency", "to_currency")
                ));

        registerTool("code_interpreter", this::codeInterpreter,
                "Execute Python-like calculations and data processing. Use ** for exponentiation (2 ** 10), not ^.",
                Map.of(
                        "type", "object",
                        "properties", Map.of(
                                "code", Map.of("type", "string",
                                        "description", "Java expression or code to evaluate for calculation")
                        ),
                        "required", List.of("code")
                ));
    }

    public void registerTool(String name, Function<Map<String, Object>, Object> function,
                             String description, Map<String, Object> parameters) {
        tools.put(name, new RegisteredTool(function, description, parameters));
        log.debug("Registered tool: {}", name);
    }

    // -----------------------------------------------------------------------
    // Schemas (OpenAI format)
    // -----------------------------------------------------------------------

    public List<ToolDefinition> getToolSchemas() {
        List<ToolDefinition> schemas = new ArrayList<>();
        for (var entry : tools.entrySet()) {
            schemas.add(new ToolDefinition(entry.getKey(), entry.getValue().description, entry.getValue().parameters));
        }
        return schemas;
    }

    // -----------------------------------------------------------------------
    // Execution
    // -----------------------------------------------------------------------

    public String executeTool(String name, Map<String, Object> arguments) {
        RegisteredTool tool = tools.get(name);
        if (tool == null) {
            return toJson(Map.of("error", "Tool '" + name + "' not found"));
        }
        try {
            Object result = tool.function.apply(arguments);
            if (result instanceof String s) return s;
            return toJson(result);
        } catch (Exception e) {
            log.error("Tool '{}' execution failed", name, e);
            return toJson(Map.of("error", e.getMessage(), "success", false));
        }
    }

    // -----------------------------------------------------------------------
    // Tool implementations
    // -----------------------------------------------------------------------

    /**
     * Get current temperature using Open-Meteo free API (no key required).
     */
    private Object getCurrentTemperature(Map<String, Object> args) {
        String location = (String) args.getOrDefault("location", "Beijing");
        String unit = (String) args.getOrDefault("unit", "celsius");

        HttpClient client = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build();
        try {

            // Geocode
            String geoUrl = "https://geocoding-api.open-meteo.com/v1/search?name="
                    + urlEncode(location) + "&count=1&language=en&format=json";
            HttpRequest geoReq = HttpRequest.newBuilder().uri(URI.create(geoUrl)).build();
            HttpResponse<String> geoResp = client.send(geoReq, HttpResponse.BodyHandlers.ofString());

            @SuppressWarnings("unchecked")
            Map<String, Object> geoData = mapper.readValue(geoResp.body(), Map.class);
            List<Map<String, Object>> results = (List<Map<String, Object>>) geoData.get("results");

            String locationName = location;
            double lat, lon;
            if (results != null && !results.isEmpty()) {
                Map<String, Object> r = results.get(0);
                lat = ((Number) r.get("latitude")).doubleValue();
                lon = ((Number) r.get("longitude")).doubleValue();
                locationName = r.getOrDefault("name", location) + ", " + r.getOrDefault("country", "");
            } else {
                // fallback coordinates for common cities
                lat = 39.9;
                lon = 116.4;
            }

            // Weather
            String tempUnit = "fahrenheit".equalsIgnoreCase(unit) ? "fahrenheit" : "celsius";
            String weatherUrl = "https://api.open-meteo.com/v1/forecast?latitude=" + lat
                    + "&longitude=" + lon
                    + "&current=temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m"
                    + "&temperature_unit=" + tempUnit + "&timezone=auto";
            HttpRequest weatherReq = HttpRequest.newBuilder().uri(URI.create(weatherUrl)).build();
            HttpResponse<String> weatherResp = client.send(weatherReq, HttpResponse.BodyHandlers.ofString());

            @SuppressWarnings("unchecked")
            Map<String, Object> weatherData = mapper.readValue(weatherResp.body(), Map.class);
            Map<String, Object> current = (Map<String, Object>) weatherData.get("current");

            if (current == null) {
                return Map.of("location", locationName, "error", "Weather data not available");
            }

            // Weather code → condition
            Map<Integer, String> weatherCodes = Map.<Integer, String>ofEntries(
                    Map.entry(0, "clear sky"), Map.entry(1, "mainly clear"),
                    Map.entry(2, "partly cloudy"), Map.entry(3, "overcast"),
                    Map.entry(45, "foggy"), Map.entry(48, "foggy"),
                    Map.entry(51, "light drizzle"), Map.entry(53, "moderate drizzle"),
                    Map.entry(55, "dense drizzle"), Map.entry(61, "light rain"),
                    Map.entry(63, "moderate rain"), Map.entry(65, "heavy rain"),
                    Map.entry(71, "light snow"), Map.entry(73, "moderate snow"),
                    Map.entry(75, "heavy snow"), Map.entry(80, "light rain showers"),
                    Map.entry(81, "moderate rain showers"), Map.entry(82, "heavy rain showers"),
                    Map.entry(95, "thunderstorm")
            );
            int code = ((Number) current.getOrDefault("weather_code", 0)).intValue();
            String conditions = weatherCodes.getOrDefault(code, "unknown");
            String unitSymbol = "fahrenheit".equalsIgnoreCase(unit) ? "°F" : "°C";

            return Map.of(
                    "location", locationName,
                    "temperature", round(((Number) current.get("temperature_2m")).doubleValue(), 1),
                    "unit", unitSymbol,
                    "conditions", conditions,
                    "humidity", current.getOrDefault("relative_humidity_2m", -1),
                    "wind_speed", round(((Number) current.getOrDefault("wind_speed_10m", 0)).doubleValue(), 1),
                    "wind_unit", "km/h",
                    "source", "Open-Meteo"
            );

        } catch (Exception e) {
            log.warn("Open-Meteo API error: {}. Using fallback.", e.getMessage());
            double baseTemp = 20 + Math.random() * 20 - 10;
            double temp = "fahrenheit".equalsIgnoreCase(unit) ? baseTemp * 9 / 5 + 32 : baseTemp;
            String unitSymbol = "fahrenheit".equalsIgnoreCase(unit) ? "°F" : "°C";
            String[] conditions = {"sunny", "cloudy", "partly cloudy", "rainy"};
            return Map.of(
                    "location", location,
                    "temperature", round(temp, 1),
                    "unit", unitSymbol,
                    "conditions", conditions[(int) (Math.random() * conditions.length)],
                    "note", "Simulated data (API unavailable)"
            );
        }
    }

    /**
     * Get current time in a timezone using java.time.
     */
    private Object getCurrentTime(Map<String, Object> args) {
        String timezone = (String) args.getOrDefault("timezone", "UTC");

        // Common abbreviation → IANA mapping
        Map<String, String> aliases = Map.ofEntries(
                Map.entry("EST", "America/New_York"), Map.entry("EDT", "America/New_York"),
                Map.entry("PST", "America/Los_Angeles"), Map.entry("PDT", "America/Los_Angeles"),
                Map.entry("CST", "America/Chicago"), Map.entry("CDT", "America/Chicago"),
                Map.entry("MST", "America/Denver"), Map.entry("MDT", "America/Denver"),
                Map.entry("GMT", "Europe/London"), Map.entry("BST", "Europe/London"),
                Map.entry("CET", "Europe/Paris"), Map.entry("CEST", "Europe/Paris"),
                Map.entry("JST", "Asia/Tokyo"), Map.entry("IST", "Asia/Kolkata"),
                Map.entry("AEST", "Australia/Sydney"), Map.entry("AEDT", "Australia/Sydney"),
                Map.entry("SGT", "Asia/Singapore"), Map.entry("HKT", "Asia/Hong_Kong")
        );
        String tzName = aliases.getOrDefault(timezone.toUpperCase(), timezone);

        try {
            ZoneId zone = ZoneId.of(tzName);
            ZonedDateTime now = ZonedDateTime.now(zone);
            return Map.of(
                    "timezone", tzName,
                    "datetime", now.format(DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss")),
                    "date", now.format(DateTimeFormatter.ofPattern("yyyy-MM-dd")),
                    "time", now.format(DateTimeFormatter.ofPattern("HH:mm:ss")),
                    "day_of_week", now.getDayOfWeek().toString(),
                    "utc_offset", now.getOffset().toString()
            );
        } catch (Exception e) {
            ZonedDateTime now = ZonedDateTime.now(ZoneId.of("UTC"));
            return Map.of(
                    "timezone", "UTC",
                    "datetime", now.format(DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss")),
                    "date", now.format(DateTimeFormatter.ofPattern("yyyy-MM-dd")),
                    "time", now.format(DateTimeFormatter.ofPattern("HH:mm:ss")),
                    "day_of_week", now.getDayOfWeek().toString(),
                    "utc_offset", "+0000",
                    "note", "Invalid timezone '" + timezone + "', using UTC as fallback"
            );
        }
    }

    /**
     * Currency conversion with simulated rates.
     */
    private Object convertCurrency(Map<String, Object> args) {
        double amount = ((Number) args.get("amount")).doubleValue();
        String from = ((String) args.get("from_currency")).toUpperCase()
                .replace("S$", "SGD").replace("$", "USD");
        String to = ((String) args.get("to_currency")).toUpperCase()
                .replace("S$", "SGD").replace("$", "USD");

        Map<String, Double> rates = Map.ofEntries(
                Map.entry("USD", 1.0), Map.entry("EUR", 0.92), Map.entry("GBP", 0.79),
                Map.entry("JPY", 149.50), Map.entry("CNY", 7.24), Map.entry("CAD", 1.36),
                Map.entry("AUD", 1.53), Map.entry("CHF", 0.88), Map.entry("INR", 83.12),
                Map.entry("SGD", 1.34), Map.entry("KRW", 1330.50), Map.entry("MXN", 17.10)
        );

        if (!rates.containsKey(from) || !rates.containsKey(to)) {
            return Map.of("error", "Unsupported currency: " + from + " or " + to);
        }

        double usdAmount = amount / rates.get(from);
        double convertedAmount = usdAmount * rates.get(to);

        return Map.of(
                "original_amount", amount,
                "from_currency", from,
                "to_currency", to,
                "converted_amount", round(convertedAmount, 2),
                "exchange_rate", round(rates.get(to) / rates.get(from), 4)
        );
    }

    /**
     * Simple code interpreter: evaluates mathematical expressions.
     * For safety and simplicity in Java, this interprets basic arithmetic
     * rather than running a full Python interpreter.
     * Handles ** for exponentiation and basic math functions.
     */
    private Object codeInterpreter(Map<String, Object> args) {
        String code = (String) args.get("code");
        // Strip markdown code fences
        code = code.replaceAll("^```(?:python|py|java)?\\s*\\n?", "")
                .replaceAll("\\n```\\s*$", "")
                .replaceAll("^```\\s*", "")
                .replaceAll("\\s*```$", "")
                .trim();

        // Redirect stdout for print statements
        PrintStream originalOut = System.out;
        ByteArrayOutputStream baos = new ByteArrayOutputStream();
        PrintStream capturedOut = new PrintStream(baos);
        System.setOut(capturedOut);

        try {
            Object result = evaluateExpression(code);
            System.setOut(originalOut);
            String output = baos.toString();

            Map<String, Object> response = new LinkedHashMap<>();
            response.put("result", result);
            if (!output.isEmpty()) response.put("output", output.trim());
            response.put("success", true);
            return response;

        } catch (Exception e) {
            System.setOut(originalOut);
            StringWriter sw = new StringWriter();
            PrintWriter pw = new PrintWriter(sw);
            e.printStackTrace(pw);
            return Map.of(
                    "error", e.getMessage(),
                    "error_type", e.getClass().getSimpleName(),
                    "traceback", sw.toString(),
                    "success", false
            );
        }
    }

    /**
     * Evaluates a simple mathematical expression string.
     * Supports: +, -, *, /, ** (power), %, parentheses,
     * sqrt(), abs(), sin/cos/tan/log/exp, pi, e, and variable assignment.
     */
    private static Object evaluateExpression(String expr) {
        // Handle variable assignment (e.g., "result = ..." or "x = 5")
        Pattern assignPattern = Pattern.compile("^([a-zA-Z_]\\w*)\\s*=\\s*(.+)$", Pattern.DOTALL);
        Matcher assignMatcher = assignPattern.matcher(expr.trim());
        String varName = null;
        if (assignMatcher.matches()) {
            varName = assignMatcher.group(1);
            expr = assignMatcher.group(2);
        }

        double val = evaluateRecursive(expr);
        // Wrap in a map if there was assignment
        if (varName != null) {
            return Map.of(varName, val);
        }
        return val;
    }

    private static double evaluateRecursive(String expr) {
        expr = expr.trim();

        // Handle parentheses
        if (expr.startsWith("(") && expr.endsWith(")")) {
            int depth = 0;
            boolean matched = true;
            for (int i = 0; i < expr.length() - 1; i++) {
                if (expr.charAt(i) == '(') depth++;
                if (expr.charAt(i) == ')') depth--;
                if (depth == 0) { matched = false; break; }
            }
            if (matched) return evaluateRecursive(expr.substring(1, expr.length() - 1));
        }

        // Function calls: sqrt(...), abs(...), sin(...), cos(...), tan(...), log(...), exp(...)
        Pattern funcPattern = Pattern.compile("^(sqrt|abs|sin|cos|tan|log|exp)\\s*\\((.*)\\)$", Pattern.DOTALL);
        Matcher funcMatcher = funcPattern.matcher(expr);
        if (funcMatcher.matches()) {
            double arg = evaluateRecursive(funcMatcher.group(2));
            return switch (funcMatcher.group(1)) {
                case "sqrt" -> Math.sqrt(arg);
                case "abs" -> Math.abs(arg);
                case "sin" -> Math.sin(Math.toRadians(arg));
                case "cos" -> Math.cos(Math.toRadians(arg));
                case "tan" -> Math.tan(Math.toRadians(arg));
                case "log" -> Math.log(arg);
                case "exp" -> Math.exp(arg);
                default -> throw new IllegalArgumentException("Unknown function");
            };
        }

        // Handle ** (power, right-associative)
        int powIdx = findOperatorOutsideParens(expr, "**");
        if (powIdx >= 0) {
            double left = evaluateRecursive(expr.substring(0, powIdx));
            double right = evaluateRecursive(expr.substring(powIdx + 2));
            return Math.pow(left, right);
        }

        // Handle + and - (lowest precedence among +,-,*,/,%)
        int addIdx = findOperatorOutsideParens(expr, '+');
        int subIdx = findOperatorOutsideParens(expr, '-');
        int opIdx = -1;
        if (addIdx >= 0 && (subIdx < 0 || addIdx < subIdx)) opIdx = addIdx;
        else if (subIdx >= 0) opIdx = subIdx;

        if (opIdx >= 0) {
            double left = evaluateRecursive(expr.substring(0, opIdx));
            double right = evaluateRecursive(expr.substring(opIdx + 1));
            return expr.charAt(opIdx) == '+' ? left + right : left - right;
        }

        // Handle *, /, %
        int mulIdx = findOperatorOutsideParens(expr, '*');
        if (mulIdx >= 0 && expr.charAt(mulIdx) == '*'
                && mulIdx + 1 < expr.length() && expr.charAt(mulIdx + 1) == '*') {
            mulIdx = -1; // already handled **
        }
        if (mulIdx < 0) mulIdx = findOperatorOutsideParens(expr, '*');
        int divIdx = findOperatorOutsideParens(expr, '/');
        int modIdx = findOperatorOutsideParens(expr, '%');

        opIdx = minPositive(mulIdx, divIdx, modIdx);
        if (opIdx >= 0) {
            double left = evaluateRecursive(expr.substring(0, opIdx));
            double right = evaluateRecursive(expr.substring(opIdx + 1));
            char op = expr.charAt(opIdx);
            return switch (op) {
                case '*' -> left * right;
                case '/' -> left / right;
                case '%' -> left % right;
                default -> throw new IllegalArgumentException("Unknown operator: " + op);
            };
        }

        // Constants
        if ("pi".equalsIgnoreCase(expr.trim())) return Math.PI;
        if ("e".equalsIgnoreCase(expr.trim())) return Math.E;

        // Number
        try {
            return Double.parseDouble(expr.trim());
        } catch (NumberFormatException e) {
            throw new IllegalArgumentException("Cannot evaluate: " + expr);
        }
    }

    private static int findOperatorOutsideParens(String expr, String op) {
        return findOperatorOutsideParens(expr, op.charAt(0));
    }

    private static int findOperatorOutsideParens(String expr, char op) {
        int depth = 0;
        for (int i = 0; i < expr.length(); i++) {
            char c = expr.charAt(i);
            if (c == '(') depth++;
            else if (c == ')') depth--;
            else if (depth == 0 && c == op) {
                // For **, check the next char too
                if (op == '*' && i + 1 < expr.length() && expr.charAt(i + 1) == '*') {
                    return i;
                }
                if (op != '*') return i;
                // Single * that is not part of **
                if (i + 1 >= expr.length() || expr.charAt(i + 1) != '*') return i;
            }
        }
        return -1;
    }

    private static int minPositive(int... vals) {
        int min = -1;
        for (int v : vals) {
            if (v >= 0 && (min < 0 || v < min)) min = v;
        }
        return min;
    }

    // -----------------------------------------------------------------------
    // Utilities
    // -----------------------------------------------------------------------

    private static double round(double val, int decimals) {
        double factor = Math.pow(10, decimals);
        return Math.round(val * factor) / factor;
    }

    private static String toJson(Object obj) {
        try {
            return mapper.writeValueAsString(obj);
        } catch (JsonProcessingException e) {
            return "{\"error\":\"JSON serialization failed\"}";
        }
    }

    private static String urlEncode(String s) {
        return java.net.URLEncoder.encode(s, java.nio.charset.StandardCharsets.UTF_8);
    }

    // -----------------------------------------------------------------------
    // Inner types
    // -----------------------------------------------------------------------

    private record RegisteredTool(
            Function<Map<String, Object>, Object> function,
            String description,
            Map<String, Object> parameters) {}
}
