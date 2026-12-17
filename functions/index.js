const {
    onDocumentCreated,
    onDocumentWritten,
} = require("firebase-functions/v2/firestore");
const admin = require("firebase-admin");
const { GoogleGenAI } = require("@google/genai");
const { onRequest } = require("firebase-functions/v2/https");

admin.initializeApp();

/**
 * SAFE Vertex AI INIT
 */
let ai = null;

try {
    ai = new GoogleGenAI({
        vertexai: true,
        project: process.env.GCLOUD_PROJECT,
        location: "us-central1",
    });
    console.log("Vertex AI initialized");
} catch (err) {
    console.error("Vertex AI init failed:", err);
}

const MODEL_NAME = "gemini-2.5-flash";

/**
 * Helpers
 */
function safeString(value, fallback = "") {
    if (value === null || value === undefined) return fallback;
    return String(value).trim();
}

function safeNumber(value) {
    if (value === null || value === undefined || value === "") return null;
    const n = Number(value);
    return Number.isNaN(n) ? null : n;
}

function clamp(num, min, max) {
    return Math.max(min, Math.min(max, num));
}

function extractJson(text) {
    if (!text) return null;

    const cleaned = String(text).trim();

    // Direct parse
    try {
        return JSON.parse(cleaned);
    } catch (_) { }

    // Try array extraction
    const arrayStart = cleaned.indexOf("[");
    const arrayEnd = cleaned.lastIndexOf("]");

    if (
        arrayStart !== -1 &&
        arrayEnd !== -1 &&
        arrayEnd > arrayStart
    ) {
        const arraySlice = cleaned.slice(
            arrayStart,
            arrayEnd + 1
        );

        try {
            return JSON.parse(arraySlice);
        } catch (_) { }
    }

    // Try object extraction
    const objStart = cleaned.indexOf("{");
    const objEnd = cleaned.lastIndexOf("}");

    if (
        objStart !== -1 &&
        objEnd !== -1 &&
        objEnd > objStart
    ) {
        const objSlice = cleaned.slice(
            objStart,
            objEnd + 1
        );

        try {
            return JSON.parse(objSlice);
        } catch (_) { }
    }

    return null;
}

function fallbackClassification(text) {
    const t = safeString(text).toLowerCase();

    let category = "general";
    let severity = 50;
    let urgencyScore = 60;
    let aiReason = "Fallback rule-based classification used.";

    if (t.includes("food") || t.includes("hungry") || t.includes("ration")) {
        category = "food";
        severity = 80;
        urgencyScore = 90;
        aiReason = "Detected food-related distress keywords.";
    }

    if (
        t.includes("medical") ||
        t.includes("injury") ||
        t.includes("blood") ||
        t.includes("accident") ||
        t.includes("unconscious") ||
        t.includes("first aid") ||
        t.includes("injured")
    ) {
        category = "medical";
        severity = 90;
        urgencyScore = 100;
        aiReason = "Detected medical emergency keywords.";
    }

    if (
        t.includes("shelter") ||
        t.includes("displaced") ||
        t.includes("homeless") ||
        t.includes("roof") ||
        t.includes("camp") ||
        t.includes("flooded house")
    ) {
        category = "shelter";
        severity = 85;
        urgencyScore = 95;
        aiReason = "Detected shelter/displacement keywords.";
    }

    if (t.includes("urgent") || t.includes("immediately") || t.includes("critical")) {
        severity = clamp(severity + 5, 0, 100);
        urgencyScore = clamp(urgencyScore + 5, 0, 100);
    }

    return {
        category,
        severity,
        urgency_score: urgencyScore,
        trust_score: 0.75,
        ai_reason: aiReason,
    };
}

async function classifyReportWithVertexAI(text) {
    if (!ai) {
        throw new Error("Vertex AI not initialized");
    }

    const prompt = `
You are classifying NGO crisis field reports.

Return ONLY valid JSON with this exact schema:
{
  "category": "medical" | "food" | "shelter" | "general",
  "severity": number,
  "urgency_score": number,
  "trust_score": number,
  "ai_reason": string
}

Rules:
- severity must be an integer from 0 to 100
- urgency_score must be an integer from 0 to 100
- trust_score must be a decimal from 0.0 to 1.0
- ai_reason must be short and specific
- Do not include markdown
- Do not include explanation outside JSON

Field report:
${text}
`;

    const response = await ai.models.generateContent({
        model: MODEL_NAME,
        contents: prompt,
    });

    const rawText = safeString(response.text);
    const parsed = extractJson(rawText);

    if (!parsed) {
        throw new Error(`Vertex AI returned non-JSON output: ${rawText}`);
    }

    const category = ["medical", "food", "shelter", "general"].includes(parsed.category)
        ? parsed.category
        : "general";

    return {
        category,
        severity: clamp(Number(parsed.severity || 50), 0, 100),
        urgency_score: clamp(Number(parsed.urgency_score || 60), 0, 100),
        trust_score: clamp(Number(parsed.trust_score || 0.75), 0, 1),
        ai_reason: safeString(parsed.ai_reason, "AI classification completed."),
    };
}

/**
 * Distance calculation (Haversine)
 */
function toRadians(deg) {
    return deg * (Math.PI / 180);
}

function calculateDistanceKm(lat1, lon1, lat2, lon2) {
    if (
        lat1 === null || lon1 === null ||
        lat2 === null || lon2 === null
    ) {
        return null;
    }

    const R = 6371;
    const dLat = toRadians(lat2 - lat1);
    const dLon = toRadians(lon2 - lon1);

    const a =
        Math.sin(dLat / 2) * Math.sin(dLat / 2) +
        Math.cos(toRadians(lat1)) *
        Math.cos(toRadians(lat2)) *
        Math.sin(dLon / 2) *
        Math.sin(dLon / 2);

    const c = 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
    return R * c;
}

/**
 * Volunteer scoring
 */
function scoreVolunteer(
    volunteer,
    category,
    incidentLat,
    incidentLon,
    priority = 3
) {
    let score = 0;

    const skillType =
        safeString(volunteer.skill_type);

    const skillLevel =
        safeString(volunteer.skill_level);

    const utilizationStatus =
        safeString(volunteer.utilization_status);

    const totalAssignments =
        Number(volunteer.total_assignments || 0);

    const availabilityStatus =
        safeString(volunteer.availability_status);

    const skills =
        Array.isArray(volunteer.skills)
            ? volunteer.skills
            : [];

    const taskPreferences =
        Array.isArray(volunteer.task_preferences)
            ? volunteer.task_preferences
            : [];

    // Skill Type Match

    if (skillType === category) {
        score += 50;
    } else {
        score += 10;
    }

    // Skills Array Match

    const categoryTitle =
        category.charAt(0).toUpperCase() +
        category.slice(1);

    if (skills.includes(categoryTitle)) {
        score += 15;
    }

    // Task Preference Match

    if (taskPreferences.includes(categoryTitle)) {
        score += 10;
    }

    // Skill Level

    if (skillLevel === "Expert") {
        score += 15;
    } else if (skillLevel === "Intermediate") {
        score += 10;
    } else {
        score += 5;
    }

    // Distance

    const volunteerLat =
        safeNumber(volunteer.current_latitude);

    const volunteerLon =
        safeNumber(volunteer.current_longitude);

    const distanceKm =
        calculateDistanceKm(
            incidentLat,
            incidentLon,
            volunteerLat,
            volunteerLon
        );

    if (distanceKm !== null) {
        const distanceScore =
            Math.max(0, 40 - distanceKm * 5);

        score += distanceScore;
    }

    // Availability

    if (availabilityStatus === "available") {
        score += 10;
    }

    // Utilization

    if (utilizationStatus === "ready") {
        score += 10;
    }

    // Urgent Incident Bonus

    if (priority === 1) {
        score += 15;
    }

    // Workload balancing

    if (totalAssignments <= 5) {
        score += 15;
    }
    else if (totalAssignments <= 15) {
        score += 5;
    }
    else if (totalAssignments <= 30) {
        score -= 10;
    }
    else {
        score -= 20;
    }
    return {
        score: Number(score.toFixed(2)),
        distance_km:
            distanceKm !== null
                ? Number(distanceKm.toFixed(2))
                : null,
    };
}

/**
 * Summary helpers
 */
function countByField(docs, fieldName) {
    const counts = {};
    for (const doc of docs) {
        const value = safeString(doc[fieldName], "__empty__");
        counts[value] = (counts[value] || 0) + 1;
    }
    return counts;
}

function averageOfField(docs, fieldName) {
    if (!docs.length) return 0;
    let total = 0;
    let count = 0;

    for (const doc of docs) {
        const n = Number(doc[fieldName]);
        if (!Number.isNaN(n)) {
            total += n;
            count += 1;
        }
    }

    if (!count) return 0;
    return Number((total / count).toFixed(1));
}



function topKey(counts, fallback = "none") {
    let bestKey = fallback;
    let bestValue = -1;

    for (const [key, value] of Object.entries(counts)) {
        if (value > bestValue && key !== "__empty__") {
            bestKey = key;
            bestValue = value;
        }
    }

    return bestKey;
}

function getRiskLevel(score) {
    if (score >= 80) return "high";
    if (score >= 50) return "medium";
    return "low";
}

async function generateAIRecommendations(summaryData) {
    if (!ai) {
        throw new Error("Vertex AI not initialized");
    }

    const prompt = `
You are an NGO operations advisor.

Analyze the operational situation and provide exactly 3 recommendations.

Return ONLY valid JSON.

Schema:

[
  {
    "title": "string",
    "recommendation": "string",
    "reason": "string",
    "priority": "high|medium|low"
  }
]

Operational Data:

${JSON.stringify(summaryData, null, 2)}
`;

    const response = await ai.models.generateContent({
        model: MODEL_NAME,
        contents: prompt,
    });

    const parsed = extractJson(
        safeString(response.text)
    );

    if (!Array.isArray(parsed)) {
        throw new Error(
            "Vertex AI did not return recommendation array"
        );
    }

    return parsed;
}

async function detectDuplicateIncident(
    reportText,
    category,
    locationName,
    recentReports
) {
    if (!ai) {
        return {
            is_duplicate: false,
            similarity_score: 0,
            matched_report_id: null,
        };
    }

    const prompt = `
You are checking whether a new NGO field report is describing an incident that has already been reported.

Return ONLY valid JSON.

Schema:
{
  "is_duplicate": true | false,
  "similarity_score": number,
  "matched_report_id": string | null
}

Rules:

- Compare meaning, not exact wording
- Consider category similarity
- Consider location similarity
- Consider whether coordinates are nearby
- Consider incident type similarity
- Reports more than 24 hours apart should rarely be duplicates
- similarity_score must be between 0.0 and 1.0
- Only mark duplicate if confidence is high

New Report:
Text: ${reportText}
Category: ${category}
Location: ${locationName}

Recent Reports:
${JSON.stringify(recentReports, null, 2)}
`;

    const response = await ai.models.generateContent({
        model: MODEL_NAME,
        contents: prompt,
    });

    const parsed = extractJson(
        safeString(response.text)
    );

    if (!parsed) {
        return {
            is_duplicate: false,
            similarity_score: 0,
            matched_report_id: null,
        };
    }

    return {
        is_duplicate: Boolean(parsed.is_duplicate),
        similarity_score: Number(
            parsed.similarity_score || 0
        ),
        matched_report_id:
            parsed.matched_report_id || null,
    };
}


async function refreshSummaries() {
    const db = admin.firestore();

    const [
        reportsSnap,
        processedSnap,
        decisionsSnap,
        assignmentsSnap,
        volunteersSnap,
        resourcesSnap,
    ] = await Promise.all([
        db.collection("reports").get(),
        db.collection("processed_reports").get(),
        db.collection("decisions").get(),
        db.collection("assignments").get(),
        db.collection("volunteers").get(),
        db.collection("resources").get(),
    ]);

    const reports = reportsSnap.docs.map((d) => d.data());
    const processed = processedSnap.docs.map((d) => d.data());
    const decisions = decisionsSnap.docs.map((d) => d.data());
    const assignments = assignmentsSnap.docs.map((d) => d.data());
    const volunteers = volunteersSnap.docs.map((d) => d.data());
    const resources = resourcesSnap.docs.map((d) => d.data());

    const processedCategoryCounts = countByField(processed, "category");
    const decisionPriorityCounts = countByField(decisions, "priority_rank");
    const volunteerAvailabilityCounts = countByField(volunteers, "availability_status");
    const resourceStatusCounts = countByField(resources, "status");
    const zoneCounts = countByField(reports, "zone_label");
console.log("ZONE COUNTS:", zoneCounts);
    const hotspotAnalysis = [];

    const totalReports = reports.length;
    const totalProcessedReports = processed.length;
    const totalDecisions = decisions.length;
    const totalAssignments = assignments.length;
    const totalVolunteers = volunteers.length;
    const totalResources = resources.length;

    for (const [zone, reportCount] of Object.entries(zoneCounts)) {

    const zoneReports = processed.filter(
        (r) => safeString(r.zone_label) === zone
    );

    const avgUrgency =
        averageOfField(zoneReports, "urgency_score");

    const hotspotScore =
        Math.min(
            100,
            Math.round(
                (reportCount * 5) +
                (avgUrgency * 0.5)
            )
        );

    hotspotAnalysis.push({
        zone_label: zone,
        report_count: reportCount,
        average_urgency: avgUrgency,
        hotspot_score: hotspotScore,
        risk_level: getRiskLevel(hotspotScore),
        updated_at: new Date(),
    });
}

    const priority1Cases = Number(decisionPriorityCounts["1"] || 0);
    const priority2Cases = Number(decisionPriorityCounts["2"] || 0);
    const priority3Cases = Number(decisionPriorityCounts["3"] || 0);

    const urgentDispatchPending = assignments.filter(
        (a) => safeString(a.deployment_status) === "urgent_dispatch_pending"
    ).length;

    const pendingAssignments = assignments.filter(
        (a) => safeString(a.assignment_status) === "pending"
    ).length;

    const urgentAssignments = assignments.filter(
        (a) => Number(a.priority_rank) === 1
    ).length;

    const availableVolunteers = Number(volunteerAvailabilityCounts["available"] || 0);
    const busyVolunteers = Number(volunteerAvailabilityCounts["busy"] || 0);

    const availableResources = Number(resourceStatusCounts["available"] || 0);
    const lowStockResources = Number(resourceStatusCounts["low_stock"] || 0);
    const outOfStockResources = Number(resourceStatusCounts["out_of_stock"] || 0);

    const dashboardSummary = {
        total_reports: totalReports,
        total_processed_reports: totalProcessedReports,
        total_decisions: totalDecisions,
        total_assignments: totalAssignments,
        total_volunteers: totalVolunteers,
        total_resources: totalResources,

        priority_1_cases: priority1Cases,
        urgent_dispatch_pending: urgentDispatchPending,

        food_cases: Number(processedCategoryCounts.food || 0),
        medical_cases: Number(processedCategoryCounts.medical || 0),
        shelter_cases: Number(processedCategoryCounts.shelter || 0),

        available_volunteers: availableVolunteers,
        busy_volunteers: busyVolunteers,

        available_resources: availableResources,
        low_stock_resources: lowStockResources,
        out_of_stock_resources: outOfStockResources,

        top_category: topKey(processedCategoryCounts, "none"),
        busiest_zone: topKey(zoneCounts, "none"),
        average_urgency: averageOfField(processed, "urgency_score"),

        last_updated: new Date(),
    };

    const insightsSummary = {
        top_category: topKey(processedCategoryCounts, "none"),
        busiest_zone: topKey(zoneCounts, "none"),
        average_urgency: averageOfField(processed, "urgency_score"),
        average_final_score: averageOfField(decisions, "final_score"),

        priority_1_count: priority1Cases,
        priority_2_count: priority2Cases,
        priority_3_count: priority3Cases,

        food_case_count: Number(processedCategoryCounts.food || 0),
        medical_case_count: Number(processedCategoryCounts.medical || 0),
        shelter_case_count: Number(processedCategoryCounts.shelter || 0),
        general_case_count: Number(processedCategoryCounts.general || 0),

        pending_assignments: pendingAssignments,
        urgent_assignments: urgentAssignments,

        available_volunteer_count: availableVolunteers,
        busy_volunteer_count: busyVolunteers,

        available_resource_count: availableResources,
        low_stock_resource_count: lowStockResources,
        out_of_stock_resource_count: outOfStockResources,

        last_updated: new Date(),
    };
console.log("Hotspot analysis generated:", hotspotAnalysis);
for (const hotspot of hotspotAnalysis) {

    await db
        .collection("hotspot_analysis")
        .doc(hotspot.zone_label)
        .set(hotspot, { merge: true });
}

    await Promise.all([
        db.collection("dashboard_summary").doc("overview").set(dashboardSummary, { merge: true }),
        db.collection("insights").doc("overview").set(insightsSummary, { merge: true }),
    ]);

    console.log("Dashboard summary and insights updated");
}

/**
 * STEP 1: PROCESS RAW REPORT → processed_reports
 */
exports.processReport = onDocumentCreated(
    {
        document: "reports/{reportId}",
        region: "asia-south1",
    },
    async (event) => {
        const data = event.data.data() || {};
        const rawText = safeString(data.text);

        const locationName = safeString(data.location_name);
        const latitude = safeNumber(data.latitude);
        const longitude = safeNumber(data.longitude);
        const zoneLabel = safeString(data.zone_label);

        const submittedByVolunteerId = safeString(data.submitted_by_volunteer_id);
        const reportSource = safeString(data.report_source, "manual");
        const residentName = safeString(data.resident_name);
        const residentContact = safeString(data.resident_contact);
        const reportStatus = safeString(data.report_status, "new");

        let classification;

        if (ai) {
            try {
                classification = await classifyReportWithVertexAI(rawText);
                console.log("Vertex AI classification:", classification);
            } catch (error) {
                console.error("Vertex AI classification failed, using fallback:", error);
                classification = fallbackClassification(rawText);
            }
        } else {
            console.log("Vertex AI unavailable, using fallback classification");
            classification = fallbackClassification(rawText);
        }

        const verificationStatus =
            classification.trust_score >= 0.50
                ? "verified"
                : "flagged";

        // Always save processed report
        await admin.firestore().collection("processed_reports").add({
            report_id: event.params.reportId,
            original_text: rawText,

            category: classification.category,
            severity: classification.severity,
            urgency_score: classification.urgency_score,
            trust_score: classification.trust_score,
            ai_reason: classification.ai_reason,

            verification_status: verificationStatus,

            location_name: locationName,
            latitude,
            longitude,
            zone_label: zoneLabel,

            submitted_by_volunteer_id: submittedByVolunteerId,
            report_source: reportSource,
            resident_name: residentName,
            resident_contact: residentContact,
            report_status: reportStatus,

            created_at: new Date(),
        });

        // VERIFIED REPORTS
        // VERIFIED REPORTS + DUPLICATE CHECK
        if (verificationStatus === "verified") {

            const recentVerifiedSnapshot =
                await admin.firestore()
                    .collection("verified_reports")
                    .orderBy("created_at", "desc")
                    .limit(10)
                    .get();

            const recentReports =
                recentVerifiedSnapshot.docs.map((doc) => ({
                    report_id: doc.data().report_id,
                    category: doc.data().category,
                    location_name: doc.data().location_name,

                    latitude: doc.data().latitude,
                    longitude: doc.data().longitude,

                    severity: doc.data().severity,
                    urgency_score: doc.data().urgency_score,

                    ai_reason: doc.data().ai_reason,

                    original_text:
                        doc.data().original_text || "",

                    created_at:
                        doc.data().created_at || null,
                }));

            const duplicateResult =
                await detectDuplicateIncident(
                    rawText,
                    classification.category,
                    locationName,
                    recentReports
                );

            if (
                duplicateResult.is_duplicate &&
                duplicateResult.similarity_score >= 0.90
            ) {

                await admin.firestore()
                    .collection("duplicate_reports")
                    .add({
                        report_id: event.params.reportId,
                        original_report_id:
                            duplicateResult.matched_report_id,

                        similarity_score:
                            duplicateResult.similarity_score,

                        status: "duplicate",

                        category: classification.category,
                        location_name: locationName,

                        created_at: new Date(),
                    });

                await admin.firestore()
                    .collection("processed_reports")
                    .where(
                        "report_id",
                        "==",
                        event.params.reportId
                    )
                    .get()
                    .then(async (snapshot) => {
                        const batch =
                            admin.firestore().batch();

                        snapshot.forEach((doc) => {
                            batch.update(doc.ref, {
                                verification_status:
                                    "duplicate",
                            });
                        });

                        await batch.commit();
                    });

                console.log(
                    `Duplicate incident detected for report ${event.params.reportId}`
                );

                return;
            }

            await admin.firestore().collection("verified_reports").add({
                report_id: event.params.reportId,

                category: classification.category,
                severity: classification.severity,
                urgency_score: classification.urgency_score,
                trust_score: classification.trust_score,
                ai_reason: classification.ai_reason,

                verification_status: "verified",

                location_name: locationName,
                latitude,
                longitude,
                zone_label: zoneLabel,

                created_at: new Date(),
            });

            console.log(
                `Report ${event.params.reportId} verified successfully`
            );
        }

        // FLAGGED REPORTS
        if (verificationStatus === "flagged") {
            await admin.firestore().collection("flagged_reports").add({
                report_id: event.params.reportId,

                category: classification.category,
                severity: classification.severity,
                urgency_score: classification.urgency_score,
                trust_score: classification.trust_score,
                ai_reason: classification.ai_reason,

                verification_status: "flagged",
                reason: "Low trust score (< 0.50)",

                location_name: locationName,
                latitude,
                longitude,
                zone_label: zoneLabel,

                created_at: new Date(),
            });

            console.log(
                `Report ${event.params.reportId} flagged due to low trust score`
            );
        }
    }
);
/**
 * STEP 2: GENERATE DECISION → decisions
 */
exports.generateDecision = onDocumentCreated(
    {
        document: "processed_reports/{id}",
        region: "asia-south1",
    },
    async (event) => {
        const data = event.data.data() || {};

        if (data.verification_status === "flagged") {
            console.log(
                `Skipping decision generation for flagged report ${data.report_id}`
            );
            return;
        }

        const urgency = Number(data.urgency_score || 0);
        const severity = Number(data.severity || 0);
        const trustScore = Number(data.trust_score || 0);
        const category = safeString(data.category, "general");

        const locationName = safeString(data.location_name);
        const latitude = safeNumber(data.latitude);
        const longitude = safeNumber(data.longitude);
        const zoneLabel = safeString(data.zone_label);

        const submittedByVolunteerId = safeString(data.submitted_by_volunteer_id);
        const reportSource = safeString(data.report_source, "manual");
        const residentName = safeString(data.resident_name);
        const residentContact = safeString(data.resident_contact);
        const reportStatus = safeString(data.report_status, "new");

        const aiReason = safeString(data.ai_reason);

        const trustScaled = trustScore * 100;
        let finalScore = urgency * 0.5 + severity * 0.3 + trustScaled * 0.2;

        if (category === "medical") {
            finalScore += 5;
        } else if (category === "shelter") {
            finalScore += 3;
        }

        finalScore = clamp(finalScore, 0, 100);

        let priority = 3;
        let action = "Monitor and respond when resources are available";

        if (finalScore >= 85) {
            priority = 1;
            action = "Immediate response required";
        } else if (finalScore >= 65) {
            priority = 2;
            action = "High priority, respond soon";
        }

        const explanation =
            `Priority ${priority} assigned because category is ${category}, ` +
            `urgency score is ${urgency}, severity is ${severity}, ` +
            `trust score is ${trustScore}, and final weighted score is ${finalScore.toFixed(1)}. ` +
            `AI reason: ${aiReason}`;

        await admin.firestore().collection("decisions").add({
            report_id: safeString(data.report_id),
            category,
            urgency_score: urgency,
            severity,
            trust_score: trustScore,
            final_score: Number(finalScore.toFixed(1)),
            priority_rank: priority,
            recommended_action: action,
            explanation,
            ai_reason: aiReason,

            location_name: locationName,
            latitude,
            longitude,
            zone_label: zoneLabel,

            submitted_by_volunteer_id: submittedByVolunteerId,
            report_source: reportSource,
            resident_name: residentName,
            resident_contact: residentContact,
            report_status: reportStatus,

            created_at: new Date(),
        });
    }
);

/**
 * STEP 3: CREATE ASSIGNMENT → assignments
 */
exports.createAssignment = onDocumentCreated(
    {
        document: "decisions/{decisionId}",
        region: "asia-south1",
    },
    async (event) => {
        const data = event.data.data() || {};

        const category = safeString(data.category, "general");
        const priority = Number(data.priority_rank || 3);
        const finalScore = Number(data.final_score || 0);
        const reportId = safeString(data.report_id);
        let missionDescription = "Field assistance required.";

        const locationName = safeString(data.location_name);
        const latitude = safeNumber(data.latitude);
        const longitude = safeNumber(data.longitude);
        const zoneLabel = safeString(data.zone_label);

        let assignedTeam = "general_response_team";
        let recommendedResource = "basic_support_kit";
        let responseTimeline = "within 24 hours";
        let deploymentStatus = "pending_review";

        if (category === "medical") {
            assignedTeam = "medical_response_team";
            recommendedResource = "first_aid_kit";
        } else if (category === "food") {
            assignedTeam = "food_supply_team";
            recommendedResource = "food_relief_package";
        } else if (category === "shelter") {
            assignedTeam = "shelter_support_team";
            recommendedResource = "temporary_shelter_kit";
        }

        if (priority === 1) {
            responseTimeline = "within 1 hour";
            deploymentStatus = "urgent_dispatch_pending";
        } else if (priority === 2) {
            responseTimeline = "within 6 hours";
            deploymentStatus = "dispatch_pending";
        }

        let assignedVolunteerId = "";
        let assignmentReason = "No matching volunteer found.";

        try {
            const volunteersSnapshot = await admin
                .firestore()
                .collection("volunteers")
                .where("availability_status", "==", "available")
                .get();

            if (!volunteersSnapshot.empty) {
                const candidates = volunteersSnapshot.docs.map((doc) => {
                    const volunteer = doc.data();
                    const scoring = scoreVolunteer(
                        volunteer,
                        category,
                        latitude,
                        longitude,
                        priority
                    );

                    return {
                        id: doc.id,
                        ...volunteer,
                        score: scoring.score,
                        distance_km: scoring.distance_km,
                    };
                });

                candidates.sort((a, b) => b.score - a.score);

                const bestVolunteer = candidates[0];
                assignedVolunteerId = bestVolunteer.id;
                assignmentReason =
                    `Selected volunteer ${bestVolunteer.id} with score ${bestVolunteer.score}, ` +
                    `skill ${safeString(bestVolunteer.skill_type)}, distance ${bestVolunteer.distance_km} km.`;

                console.log("Volunteer candidates:", candidates);
                console.log("Best volunteer selected:", bestVolunteer);
            }
        } catch (error) {
            console.error("Error finding volunteer:", error);
        }

        const coordinationExplanation =
            `Assigned ${assignedTeam} with ${recommendedResource} because category is ${category}, ` +
            `priority rank is ${priority}, final score is ${finalScore}. ${assignmentReason}`;


            try {
    const processedSnapshot = await admin
        .firestore()
        .collection("processed_reports")
        .where("report_id", "==", reportId)
        .limit(1)
        .get();

    if (!processedSnapshot.empty) {
        missionDescription = safeString(
            processedSnapshot.docs[0].data().original_text,
            missionDescription
        );
    }
} catch (error) {
    console.error("Mission description fetch failed:", error);
}
        const assignmentRef = await admin.firestore().collection("assignments").add({
            report_id: reportId,
            decision_id: event.params.decisionId,
            category,
            priority_rank: priority,
            final_score: finalScore,
            assigned_team: assignedTeam,
            recommended_resource: recommendedResource,
            response_timeline: responseTimeline,
            deployment_status: deploymentStatus,
            coordination_explanation: coordinationExplanation,
            mission_description: missionDescription,

            location_name: locationName,
            latitude,
            longitude,
            zone_label: zoneLabel,

            assigned_volunteer_id: assignedVolunteerId,
            assignment_status: "pending",
            accepted_at: null,
            completed_at: null,

            created_at: new Date(),
        });

        if (assignedVolunteerId !== "") {
            try {
                await admin.firestore().collection("volunteers").doc(assignedVolunteerId).update({
                    availability_status: "busy",
                    utilization_status: "assigned",
                    active_assignment_id: assignmentRef.id,

                    total_assignments:
                        admin.firestore.FieldValue.increment(1),
                });

                console.log(`Linked volunteer ${assignedVolunteerId} to assignment ${assignmentRef.id}`);
            } catch (error) {
                console.error("Error updating volunteer after assignment creation:", error);
            }
        } else {
            console.log(`No matching volunteer found for decision ${event.params.decisionId}`);
        }
    }
);

/**
 * STEP 4: AUTOMATED SUMMARY UPDATES
 * Triggers on writes to operational collections
 */
exports.refreshDashboardSummaryFromReports = onDocumentWritten(
    {
        document: "reports/{id}",
        region: "asia-south1",
    },
    async () => {
        await refreshSummaries();
    }
);

exports.refreshDashboardSummaryFromProcessedReports = onDocumentWritten(
    {
        document: "processed_reports/{id}",
        region: "asia-south1",
    },
    async () => {
        await refreshSummaries();
    }
);

exports.refreshDashboardSummaryFromDecisions = onDocumentWritten(
    {
        document: "decisions/{id}",
        region: "asia-south1",
    },
    async () => {
        await refreshSummaries();
    }
);

exports.refreshDashboardSummaryFromAssignments = onDocumentWritten(
    {
        document: "assignments/{id}",
        region: "asia-south1",
    },
    async () => {
        await refreshSummaries();
    }
);

exports.refreshDashboardSummaryFromVolunteers = onDocumentWritten(
    {
        document: "volunteers/{id}",
        region: "asia-south1",
    },
    async () => {
        await refreshSummaries();
    }
);

exports.refreshDashboardSummaryFromResources = onDocumentWritten(
    {
        document: "resources/{id}",
        region: "asia-south1",
    },
    async () => {
        await refreshSummaries();
    }
);

/**
 * STEP 5: ASSIGNMENT LIFECYCLE
 * Handles:
 * - pending -> accepted
 * - accepted -> completed
 * - volunteer release on completion
 */
exports.handleAssignmentLifecycle = onDocumentWritten(
    {
        document: "assignments/{assignmentId}",
        region: "asia-south1",
    },
    async (event) => {
        if (!event.data || !event.data.after.exists) {
            return;
        }

        const before = event.data.before.exists ? event.data.before.data() : {};
        const after = event.data.after.data() || {};

        const assignmentId = event.params.assignmentId;
        const beforeStatus = safeString(before.assignment_status);
        const afterStatus = safeString(after.assignment_status);
        const assignedVolunteerId = safeString(after.assigned_volunteer_id);

        // Nothing changed that matters
        if (beforeStatus === afterStatus) {
            return;
        }

        const assignmentRef = admin.firestore().collection("assignments").doc(assignmentId);
        const updates = {};

        // When accepted -> stamp accepted_at
        if (afterStatus === "accepted" && !after.accepted_at) {
            updates.accepted_at = new Date();
        }

        // When completed -> stamp completed_at
        if (afterStatus === "completed" && !after.completed_at) {
            updates.completed_at = new Date();
        }

        // Update assignment timestamps if needed
        if (Object.keys(updates).length > 0) {
            await assignmentRef.update(updates);
        }

        // Release volunteer when assignment becomes completed
        if (beforeStatus !== "completed" && afterStatus === "completed" && assignedVolunteerId) {
            try {
                await admin.firestore().collection("volunteers").doc(assignedVolunteerId).update({
                    availability_status: "available",
                    utilization_status: "ready",
                    active_assignment_id: "",
                });

                console.log(
                    `Released volunteer ${assignedVolunteerId} after completion of assignment ${assignmentId}`
                );
            } catch (error) {
                console.error("Error releasing volunteer after assignment completion:", error);
            }
        }

        console.log(
            `Assignment lifecycle handled for ${assignmentId}: ${beforeStatus} -> ${afterStatus}`
        );
    }
);




/**
 * STEP 6: MAP INTELLIGENCE BACKEND
 * Returns map-ready data for:
 * - incident reports
 * - assignments
 * - volunteers
 */
exports.getMapData = onRequest(
    {
        region: "asia-south1",
        cors: true,
    },
    async (req, res) => {
        try {
            const db = admin.firestore();

            const [reportsSnap, assignmentsSnap, volunteersSnap] = await Promise.all([
                db.collection("processed_reports").orderBy("created_at", "desc").limit(100).get(),
                db.collection("assignments").orderBy("created_at", "desc").limit(100).get(),
                db.collection("volunteers").get(),
            ]);

            const reports = reportsSnap.docs
                .map((doc) => {
                    const d = doc.data();

                    return {
                        id: doc.id,
                        source_id: safeString(d.report_id),
                        type: "report",
                        category: safeString(d.category, "general"),
                        priority_rank: null,
                        urgency_score: safeNumber(d.urgency_score),
                        severity: safeNumber(d.severity),
                        zone_label: safeString(d.zone_label),
                        location_name: safeString(d.location_name),
                        latitude: safeNumber(d.latitude),
                        longitude: safeNumber(d.longitude),
                        status: safeString(d.report_status, "new"),
                        ai_reason: safeString(d.ai_reason),
                        created_at: d.created_at || null,
                        marker_color:
                            safeString(d.category) === "medical"
                                ? "red"
                                : safeString(d.category) === "food"
                                    ? "orange"
                                    : safeString(d.category) === "shelter"
                                        ? "purple"
                                        : "gray",
                    };
                })
                .filter((x) => x.latitude !== null && x.longitude !== null);

            const assignments = assignmentsSnap.docs
                .map((doc) => {
                    const d = doc.data();
                    const priority = safeNumber(d.priority_rank);

                    return {
                        id: doc.id,
                        report_id: safeString(d.report_id),
                        assigned_volunteer_id: safeString(d.assigned_volunteer_id),
                        type: "assignment",
                        category: safeString(d.category, "general"),
                        priority_rank: priority,
                        final_score: safeNumber(d.final_score),
                        zone_label: safeString(d.zone_label),
                        location_name: safeString(d.location_name),
                        latitude: safeNumber(d.latitude),
                        longitude: safeNumber(d.longitude),
                        assignment_status: safeString(d.assignment_status, "pending"),
                        deployment_status: safeString(d.deployment_status),
                        response_timeline: safeString(d.response_timeline),
                        created_at: d.created_at || null,
                        marker_color:
                            priority === 1 ? "red" :
                                priority === 2 ? "yellow" :
                                    "blue",
                    };
                })
                .filter((x) => x.latitude !== null && x.longitude !== null);

            const volunteers = volunteersSnap.docs
                .map((doc) => {
                    const d = doc.data();

                    return {
                        id: doc.id,
                        type: "volunteer",
                        name: safeString(d.name),
                        skill_type: safeString(d.skill_type),
                        assigned_zone: safeString(d.assigned_zone),
                        availability_status: safeString(d.availability_status),
                        utilization_status: safeString(d.utilization_status),
                        active_assignment_id: safeString(d.active_assignment_id),
                        latitude: safeNumber(d.current_latitude),
                        longitude: safeNumber(d.current_longitude),
                        contact: safeString(d.contact),
                        marker_color:
                            safeString(d.availability_status) === "busy" ? "blue" : "green",
                    };
                })
                .filter((x) => x.latitude !== null && x.longitude !== null);

            const zoneCounts = {};
            for (const r of reports) {
                const z = r.zone_label || "Unknown";
                zoneCounts[z] = (zoneCounts[z] || 0) + 1;
            }

            let hotspotZone = "none";
            let maxCount = 0;
            for (const [zone, count] of Object.entries(zoneCounts)) {
                if (count > maxCount) {
                    hotspotZone = zone;
                    maxCount = count;
                }
            }

            res.status(200).json({
                success: true,
                summary: {
                    total_reports_on_map: reports.length,
                    total_assignments_on_map: assignments.length,
                    total_volunteers_on_map: volunteers.length,
                    hotspot_zone: hotspotZone,
                    hotspot_zone_case_count: maxCount,
                },
                reports,
                assignments,
                volunteers,
            });
        } catch (error) {
            console.error("Error in getMapData:", error);
            res.status(500).json({
                success: false,
                message: "Failed to fetch map data",
                error: error.message,
            });
        }
    }
);

exports.getResourceCommandCenter = onRequest(
    {
        region: "asia-south1",
        cors: true,
    },
    async (req, res) => {
        try {
            const db = admin.firestore();

            // Fetch collections
            const volunteersSnapshot = await db.collection("volunteers").get();
            const resourcesSnapshot = await db.collection("resources").get();
            const assignmentsSnapshot = await db.collection("assignments").get();
            const reportsSnapshot = await db.collection("processed_reports").get();

            // -----------------------------
            // Volunteers
            // -----------------------------
            const totalVolunteers = volunteersSnapshot.size;

            let availableVolunteers = 0;
            let busyVolunteers = 0;

            volunteersSnapshot.forEach((doc) => {
                const v = doc.data();

                if (v.availability_status === "available") {
                    availableVolunteers++;
                }

                if (
                    v.availability_status === "busy" ||
                    v.utilization_status === "assigned"
                ) {
                    busyVolunteers++;
                }
            });

            // -----------------------------
            // Resources
            // -----------------------------
            const totalResources = resourcesSnapshot.size;

            let lowStockResources = 0;
            let outOfStockResources = 0;

            resourcesSnapshot.forEach((doc) => {
                const r = doc.data();

                if (r.status === "low_stock") {
                    lowStockResources++;
                }

                if (r.status === "out_of_stock") {
                    outOfStockResources++;
                }
            });

            // -----------------------------
            // Assignments
            // -----------------------------
            let pendingAssignments = 0;
            let completedAssignments = 0;
            let urgentAssignments = 0;

            assignmentsSnapshot.forEach((doc) => {
                const a = doc.data();

                if (a.assignment_status === "completed") {
                    completedAssignments++;
                } else {
                    pendingAssignments++;
                }

                if (a.priority_rank === 1) {
                    urgentAssignments++;
                }
            });

            // -----------------------------
            // Reports
            // -----------------------------
            let medicalCases = 0;
            let foodCases = 0;
            let shelterCases = 0;
            let generalCases = 0;

            let totalUrgency = 0;
            let totalScore = 0;

            const categoryCount = {};

            reportsSnapshot.forEach((doc) => {
                const r = doc.data();

                const category = safeString(r.category, "general");

                categoryCount[category] =
                    (categoryCount[category] || 0) + 1;

                if (category === "medical") medicalCases++;
                else if (category === "food") foodCases++;
                else if (category === "shelter") shelterCases++;
                else generalCases++;

                totalUrgency += Number(r.urgency_score || 0);

                totalScore +=
                    Number(r.urgency_score || 0) +
                    Number(r.severity || 0);
            });

            // -----------------------------
            // Top Category
            // -----------------------------
            let topCategory = "general";
            let maxCount = 0;

            Object.entries(categoryCount).forEach(
                ([category, count]) => {
                    if (count > maxCount) {
                        maxCount = count;
                        topCategory = category;
                    }
                }
            );

            const averageUrgency =
                reportsSnapshot.size > 0
                    ? Number(
                        (
                            totalUrgency /
                            reportsSnapshot.size
                        ).toFixed(1)
                    )
                    : 0;

            const averageFinalScore =
                reportsSnapshot.size > 0
                    ? Number(
                        (
                            totalScore /
                            reportsSnapshot.size
                        ).toFixed(1)
                    )
                    : 0;

            // -----------------------------
            // Response
            // -----------------------------
            res.status(200).json({
                total_volunteers: totalVolunteers,
                available_volunteers: availableVolunteers,
                busy_volunteers: busyVolunteers,

                total_resources: totalResources,
                low_stock_resources: lowStockResources,
                out_of_stock_resources: outOfStockResources,

                pending_assignments: pendingAssignments,
                completed_assignments: completedAssignments,
                urgent_assignments: urgentAssignments,

                medical_case_count: medicalCases,
                food_case_count: foodCases,
                shelter_case_count: shelterCases,
                general_case_count: generalCases,

                average_urgency: averageUrgency,
                average_final_score: averageFinalScore,

                top_category: topCategory,

                last_updated: new Date(),
            });
        } catch (error) {
            console.error(
                "Resource Command Center Error:",
                error
            );

            res.status(500).json({
                success: false,
                error: error.message,
            });
        }
    }
);

exports.generateCommandCenterAlerts = onDocumentWritten(
    {
        document: "dashboard_summary/overview",
        region: "asia-south1",
    },
    async () => {
        const db = admin.firestore();

        try {
            const resourcesSnapshot =
                await db.collection("resources").get();

            const volunteersSnapshot =
                await db.collection("volunteers").get();

            const reportsSnapshot =
                await db.collection("processed_reports").get();

            const alerts = [];

            // --------------------------
            // Resource Alerts
            // --------------------------

            resourcesSnapshot.forEach((doc) => {
                const data = doc.data();

                if (data.status === "low_stock") {
                    alerts.push({
                        alert_type: "resource",
                        severity: "medium",
                        message: `${data.resource_name} is running low`,
                        created_at: new Date(),
                    });
                }

                if (data.status === "out_of_stock") {
                    alerts.push({
                        alert_type: "resource",
                        severity: "high",
                        message: `${data.resource_name} is out of stock`,
                        created_at: new Date(),
                    });
                }
            });

            // --------------------------
            // Volunteer Alerts
            // --------------------------

            let availableCount = 0;

            volunteersSnapshot.forEach((doc) => {
                const data = doc.data();

                if (
                    data.availability_status === "available"
                ) {
                    availableCount++;
                }
            });

            if (availableCount < 3) {
                alerts.push({
                    alert_type: "volunteer",
                    severity: "high",
                    message:
                        "Very few volunteers are currently available",
                    created_at: new Date(),
                });
            }

            // --------------------------
            // Medical Demand Alert
            // --------------------------

            let medicalCount = 0;

            reportsSnapshot.forEach((doc) => {
                const data = doc.data();

                if (data.category === "medical") {
                    medicalCount++;
                }
            });

            if (medicalCount >= 10) {
                alerts.push({
                    alert_type: "medical",
                    severity: "high",
                    message:
                        "High medical demand detected across active reports",
                    created_at: new Date(),
                });
            }

            // --------------------------
            // Replace old alerts
            // --------------------------

            const oldAlerts =
                await db.collection("command_center_alerts").get();

            const batch = db.batch();

            oldAlerts.forEach((doc) => {
                batch.delete(doc.ref);
            });

            await batch.commit();

            for (const alert of alerts) {
                await db
                    .collection("command_center_alerts")
                    .add(alert);
            }

            console.log(
                `Generated ${alerts.length} command center alerts`
            );
        } catch (error) {
            console.error(
                "Command Center Alert Error:",
                error
            );
        }
    }
);

exports.generateOperationalRecommendations = onDocumentWritten(
    {
        document: "dashboard_summary/overview",
        region: "asia-south1",
    },
    async (event) => {
        try {
            const db = admin.firestore();

            const summaryDoc =
                await db
                    .collection("dashboard_summary")
                    .doc("overview")
                    .get();

            if (!summaryDoc.exists) {
                return;
            }

            const summaryData = summaryDoc.data();

            const recommendations =
                await generateAIRecommendations(
                    summaryData
                );

            const oldDocs =
                await db
                    .collection("ai_recommendations")
                    .get();

            const batch = db.batch();

            oldDocs.forEach((doc) => {
                batch.delete(doc.ref);
            });

            await batch.commit();

            for (const recommendation of recommendations) {
                await db
                    .collection("ai_recommendations")
                    .add({
                        title: safeString(
                            recommendation.title
                        ),
                        recommendation: safeString(
                            recommendation.recommendation
                        ),
                        reason: safeString(
                            recommendation.reason
                        ),
                        priority: safeString(
                            recommendation.priority,
                            "medium"
                        ),
                        created_at: new Date(),
                    });
            }

            console.log(
                `Generated ${recommendations.length} AI recommendations`
            );
        } catch (error) {
            console.error(
                "AI Recommendation Error:",
                error
            );
        }
    }
);